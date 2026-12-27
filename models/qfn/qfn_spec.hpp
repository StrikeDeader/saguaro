// models/qfn/qfn_spec.hpp - the QFN family's declaration (ref/ARCH-saguaro.md 3; PLAN-p4-qfn-model-1 part 1;
// ref/DESIGN-metal-unify.md section 2 rule 2): the ModelSpec's seat for Qwen3.8-Flash-Next / Qwen4-35B-A3B
// (engines/qfn, the "qfn" family - architecture "qwen4exp"; the Qwen3.6-35B-A3B "qwen35moe" path is the
// engine's own second family and is not this one), and the conversation's eight state parts declared in
// the runtime's form (saguaro::model::StatePart - runtime/conv's Store reads ModelSpec::state, one entry
// per part, in this order).
//
// Pure: the pack's GGUF header and the geometry arithmetic only - no GPU, no engine, no allocation
// (ARCH 3: "describe() is pure - from the artifact + the host facts"). The pack's geometry is the
// engine's own (strata::core::ModelGeometry), read with the engine's own reader: saguaro_qfn/core/
// family_layout.hpp's geometry_from_gguf - header-only and GPU-free, shared by the engine, its tools
// and its unit tests (the runtime driver's path, as geometry_table.hpp's choose_geometry_for takes,
// minus its env read). describe() is total: a pack that will not declare lands the empty spec (the
// family's identity, zeros) and bind() names the error.
//
// THE EIGHT PARTS are the design's (rule 2; saguaro_qfn/core/step.hpp's StatePart names, in the design's
// order), at the CUDA/HIP session's shape - step.hpp:59: "CudaStep's parts are the session's own
// QSA/GDN buffers (the host carves them); MetalStep's are the window's". Every figure below is the
// session's own, cited at the part from the engine's carve (session.cpp's session_bytes / gdn_state_
// floats / ple_hist_bytes, layer.cpp's qsa_state_bytes, conversation_snapshot.hpp's checkpoint free
// functions). MetalStep's window figures are saguaro_qfn/core/metal_state.hpp's (mu-6b); the two figures the
// two disagreed on are SETTLED (qfn-mu6b-2, the store unit's layout calls): `pooled` at 128 a cell (the
// MSL stride is the referee - qsa.metal/qsa.hpp/kv_cell_bytes/slot_alloc all agree; step.hpp's first
// figure misread the block-row stride and is corrected there) and `indexer_tail` at this declared
// (session) shape - the window's 4-row ring is a superset whose extra row is redundant with pooled. The
// resolutions are at each part below and in metal_state.hpp's notes.
//
// The weights' bytes come from the pack's tensor tables (size_weights below).
// The step's scratch is the engine's (its sessions' buffers, not per row): describe() names none; the placement counts
// an estimate of it.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "saguaro_qfn/artifact/gguf_reader.hpp"
#include "saguaro_qfn/artifact/model_family.hpp"
#include "saguaro_qfn/core/family_layout.hpp"
#include "saguaro_qfn/core/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace saguaro::model::qfn {

inline constexpr const char* kFamily = "qfn";
/// The engine's trained context (generate.cpp's --yarn-orig-ctx default; YaRN extends past it, the
/// declaration names the trained one).
inline constexpr int64_t kTrainedContext = 262144;
/// The picture reader's VRAM while it encodes and its largest picture (vision "elastic_mib" and "max_tokens").
inline constexpr uint64_t kVisionLoan = 1536ull << 20;
inline constexpr int kPictureTokens = 1024;

namespace sm = saguaro::model;

// ---- the pack's geometry (the engine's ModelGeometry + the identity facts) --------------------------------

struct Geometry {
    strata::core::ModelGeometry g;   ///< the engine's own geometry (family_layout.hpp's reader)
    std::string architecture;        ///< "qwen4exp" (model_family.hpp's string)
    std::string name;                ///< the pack's file name
    int64_t trained_context = kTrainedContext;
    int64_t top_k = 0;               ///< the experts per token the file gives (geometry_from_gguf's output)
};

/// Reads a pack's geometry (CPU: the GGUF header only). False with `err`: describe_config() lands the
/// empty spec on it (describe() is total). Only the family the engine runs declares (model_family_runs:
/// Qwen3.6-35B-A3B's "qwen35moe" is the engine's other path, refused here by name).
inline bool read_geometry(const std::string& pack, Geometry& out, std::string& err) {
    strata::GgufFile f(pack);   // (throws on an unreadable file - the caller's try/catch is describe_config's)
    const strata::ModelFamily family = strata::model_family(f);
    if (family != strata::ModelFamily::Qwen4Exp) {
        err = family == strata::ModelFamily::Unknown
                  ? pack + ": not a model family the qfn family serves (general.architecture is not qwen4exp)"
                  : std::string(strata::model_family_title(family)) + " (architecture '" +
                        strata::model_family_arch(family) + "') is the engine's other family, not qfn's";
        return false;
    }
    if (!strata::core::geometry_from_gguf(f, out.g, out.top_k, err, false)) return false;
    out.architecture = strata::model_family_arch(family);
    out.name = std::filesystem::path(pack).filename().string();
    return true;
}

// ---- the answer_reserve (D-001: compiled per family; the table's row is the source, never a setting) -------

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // the table carries a qfn row today; the fallback keeps describe() total
}

// ---- the eight state parts (the design's rule 2, the session's figures) -------------------------------------
//
// The per-cell parts are declared with the Store's convention (runtime/conv's store.cpp part_bytes:
// cells x bytes_per_cell for the whole part): bytes_per_cell is the part's TOTAL per cell over its
// extent (the QSA layers), and `blocks` is the run structure inside one region (model.hpp's StatePart:
// run b's cell p at (b x region cells + p) x bytes_per_cell / blocks). The fixed parts move whole.
//
//   kv_q8        per cell, per QSA layer: K and V int8 - n_head_kv x head_dim bytes a side
//                (layer.hpp's QsaState k_q/v_q, Plan v0.3 P7's INT8 KV; the window's 512 + 512 is the
//                same figure: 2 KV heads x 256 head width). Runs: one per (QSA layer, side), layer
//                major - run b is layer b/2's, K when b even - the session's per-layer k_q/v_q arrays.
//                Tier::both: QFN's KV streaming (--kv-resident; the Store's window slides the older
//                cells to the host tier - store.hpp's window rule, kv_host_growth.hpp).
//   kv_scale     per cell, per QSA layer: one FP16 scale per 64 values, per head, per side
//                (layer.hpp's k_scale/v_scale). Runs as kv_q8's.
//   pooled       per cell, per QSA layer: the pooled indexer keys - idx_dim keys (the geometry's
//                idx_key_dim) of idx_key_bytes a cell-block of idx_block cells (layer.cpp's
//                qsa_state_bytes "pooled": pooled_rows x
//                idx_dim x qsa_idx_key_bytes(qsa_idx_fp16()); the keys are fp32 by default -
//                qsa.hpp's qsa_idx_key_bytes - so idx_dim x 4 / idx_block a cell; SAGUARO_IDX_FP16
//                (HIP-only, opt-in) halves it). SETTLED (qfn-mu6b-2, metal_state.hpp's open question):
//                128 a cell is the figure - the MSL stride is the referee (qsa.metal's qsa_prep strides
//                pooled[b * ID + tid] at ID = 128 floats: one 512-byte row per idx_block = 4 cells), and
//                the session's qsa_state_bytes AND the window's kv_cell_bytes/slot_alloc all count 128 a
//                cell; step.hpp's first figure (128 per four cells, 32 a cell) misread the block-row stride
//                and is corrected there. This declaration takes the session's own figure, as it always did.
//   gdn          fixed: the GDN recurrence state - ssm_state_size x ssm_v_heads x ssm_state_size floats
//                a GDN layer (session.cpp's gdn_state_floats, first term; GdnBuffers::state).
//   conv_hist    fixed: the GDN conv history - ssm_conv_channels x (ssm_d_conv - 1) floats a GDN layer
//                (gdn_state_floats, second term; GdnBuffers::conv_state). NOTE: the session carves gdn
//                and conv_hist as ONE contiguous state per GDN layer (gdn_state_floats sums both; the
//                two pointers point into one carve), while the design declares two parts. SETTLED
//                (qfn-mu6b-2, the store unit's call): the two declared parts stay two - each a fixed part
//                the Store moves whole, one run each - and the engine-side binding maps the two declared
//                regions onto the session's per-layer carve's two halves in gdn_state_floats' order (the
//                recurrence state first, the conv history after), the way GdnBuffers::state/conv_state
//                already point into the one carve.
//   ple_hist     fixed: NG_HIST rows of hc x n_embd floats - the PLE conv's history (session.cpp's
//                ple_hist_bytes; ngram.hpp: NG_HIST = (PLE_CONV_KERNEL - 1) x NGRAM_SIZE = 9,
//                NG_HC_DIM = NG_HC x n_embd). One set, not per layer.
//   indexer_tail fixed: each QSA layer's indexer tail rows and dead key - (idx_block - 1) x idx_dim
//                floats of tail + idx_dim floats of dead (layer.cpp's qsa_state_bytes "tail"/"dead";
//                the checkpoint's tails/dead). SETTLED (qfn-mu6b-2): this declared shape is the store's
//                figure; the window's checkpoint_save counts its ts as [idx_block][idx_dim] (one row more,
//                metal_state.hpp's figure) - the extra row is the block's 4th cell, which both backends
//                pool on completion and the session never stores in the tail (native_qsa_indexer.cu's
//                `slot < R - 1`), so the declared 3-row tail is the live state and the window's ring is a
//                superset (the store unit's Metal binding maps this shape onto the ring). The session also
//                carries a small per-state int32 block_pos array (qsa_state_bytes's "block_pos", the
//                checkpoint's block_pos) the design's eight parts do not name. SETTLED (qfn-mu6b-2): it
//                is not a part - qsa.hpp names it scratch ("the kernel writes the completed block's
//                first-cell position here"; "kept only as a readable record of the rotation position"),
//                the pooling kernel writes it every launch and nothing reads it as state, and the window's
//                own checkpoint clears it (checkpoint_save's c.block_pos.clear()) - derived scratch stays
//                in the session's carve, the eight parts stand.
//   mtp_kv       per cell: the MTP drafter's K/V - the kv parts' combined bytes a cell, one set per
//                drafting conversation (DRAFT-3; the session's drafter state is a QsaState in ring
//                mode - qsa_state_bytes's ring_cells; the window's mkq_/mvq_/mksc_/mvsc_/mpooled_).
//                One position-major run a cell (blocks = 1, the StatePart default): the run-major
//                layout gives every run bytes_per_cell / blocks bytes (model.hpp's StatePart), and the
//                drafter's K, V, scale and pooled bytes within a cell have unequal natural runs (kv_q8's
//                512-a-side, kv_scale's 16, pooled's 128), so they cannot be separate equal runs - the
//                part is one run the runtime grows, windows, parks and saves run by run (store.cpp's
//                write_parts / read_file), and the Metal binding reads the per-cell layout within it.
//                A 3-run declaration truncated: 11840 bytes a cell over 30 runs is not whole (30 x 394 =
//                11820), so the session file came out 20 bytes a cell short of its declared size and
//                read_file refused it - qfn_store_test's G4 round trip caught it; metal_state.hpp's window
//                figure carries no run structure either.  Declared here; the drafter's registration
//                through Model::drafter() is MU-6's.
//   AS BOUND (qfn_state.cpp, 1.4.4): gdn holds both halves, layer by layer, the recurrence then the conv history, as
//   the session's kernels take them; conv_hist is not a part of its own.  "seq": where the state stands (SeqState).
//   Every stage of a layer split has its own set of the first six, in stage order; then seq, then mtp_kv.
//   Streamed (--kv-resident below the context): kv_q8 and kv_scale live in the host tier whole - the card holds a cache
//   of their pages, the seat's, not a part.

/// A picture's place in a conversation: its first image token's cell and its grid.
struct PictureRun {
    int32_t at = 0, nx = 0, ny = 0;
};
inline constexpr int kMaxPictures = 4096;   // (IMG1's own limit)

/// What a conversation carries beside its arrays (the "seq" part, host memory).
struct SeqState {
    int64_t pos = 0;             ///< the positions the state holds
    uint64_t stamp = 0;          ///< changes with every move of the state (never the same twice in one process)
    int32_t prev[2] = {-1, -1};  ///< the last two tokens, oldest first (SessionState::ple_prev)
    int32_t rope_level = 0;      ///< SessionState::rope_level (YaRN)
    int32_t bound = 0;           ///< 1: written by a seat (a fresh part is all zeros)
    int32_t n_pictures = 0;      ///< its pictures, in order (their cells' M-RoPE positions follow from them)
    PictureRun pictures[kMaxPictures] = {};
};

/// One stage of the split, as its parts are declared: layers [begin, end) on `dev`.
struct StageRange {
    int64_t begin = 0, end = 0;
    int dev = sm::kAnyDevice;
};

inline std::vector<sm::StatePart> state_parts(const Geometry& geo, std::vector<StageRange> stages = {},
                                              bool streamed = false) {
    using SP = sm::StatePart;
    const strata::core::ModelGeometry& g = geo.g;
    if (stages.empty()) stages.push_back({0, g.n_layers, sm::kAnyDevice});
    // the per-cell figures, one QSA layer's worth (the session's own; cited at each part above)
    const uint64_t kv_q8_layer = 2ull * (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;          // K + V int8
    const uint64_t kv_scale_layer = 2ull * (uint64_t) g.n_head_kv * ((uint64_t) g.head_dim / 64) * 2ull;  // FP16 per 64
    const uint64_t pooled_layer = (uint64_t) g.idx_key_dim * 4 / (uint64_t) g.idx_block;          // fp32 keys (default)

    std::vector<SP> out;
    for (const StageRange& st : stages) {
        const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
        const int64_t in_range = st.end / I - st.begin / I;
        const int64_t n_qsa = std::max<int64_t>(in_range, g.n_qsa_layers() > 0 ? 1 : 0);   // (session_init's counts)
        const int64_t n_gdn = (st.end - st.begin) - in_range;
        const sm::LayerRange layers{(int) st.begin, (int) st.end};
        auto per_cell = [&](const char* name, uint64_t bytes_per_cell, int blocks, bool host) {
            SP p;
            p.name = name;
            p.tiers = host ? sm::Tier::host : sm::Tier::vram;
            p.bytes_per_cell = bytes_per_cell;
            p.layers = layers;
            p.dev = host ? -1 : st.dev;
            p.blocks = blocks;
            p.unit = (int) g.idx_block;   // (a K/V page is one indexer block: [page][kv_head][cell][value], qsa.hpp)
            p.pinned = host;
            p.in_place = true;   // (as QFN's elastic slots: the captured graphs hold these addresses)
            out.push_back(p);
        };
        auto fixed = [&](const char* name, uint64_t bytes) {
            SP p;
            p.name = name;
            p.tiers = sm::Tier::vram;
            p.fixed_bytes = bytes;
            p.layers = layers;
            p.dev = st.dev;
            p.in_place = true;
            out.push_back(p);
        };
        per_cell("kv_q8", (uint64_t) n_qsa * kv_q8_layer, (int) (2 * n_qsa), streamed);        // one run per (QSA layer, K/V side)
        per_cell("kv_scale", (uint64_t) n_qsa * kv_scale_layer, (int) (2 * n_qsa), streamed);  // as kv_q8's
        per_cell("pooled", (uint64_t) n_qsa * pooled_layer, (int) n_qsa, false);               // one run per QSA layer
        fixed("gdn", (uint64_t) n_gdn * ((uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
                                         (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1)) * 4);
        fixed("ple_hist", 4ull * (uint64_t) g.hc * (uint64_t) g.n_embd * 9);   // NG_HIST = 9 rows
        fixed("indexer_tail", (uint64_t) n_qsa * (uint64_t) g.idx_block * (uint64_t) g.idx_key_dim * 4);   // tail rows, then the dead key
    }
    {
        SP p;
        p.name = "seq";
        p.tiers = sm::Tier::host;
        p.fixed_bytes = (sizeof(SeqState) + 63) / 64 * 64;
        p.dev = -1;
        out.push_back(p);
    }
    // the drafter's own layer (one QSA layer's K/V, no indexer: mtp.cpp), with it on the last stage's card
    auto drafter = [&](const char* name, uint64_t bytes_per_cell) {
        SP p;
        p.name = name;
        p.tiers = streamed ? sm::Tier::host : sm::Tier::vram;
        p.bytes_per_cell = bytes_per_cell;
        p.layers = sm::LayerRange{(int) g.n_layers, (int) g.n_layers + 1};
        p.dev = streamed ? -1 : stages.back().dev;
        p.blocks = 2;
        p.unit = (int) g.idx_block;
        p.pinned = streamed;
        p.in_place = true;
        out.push_back(p);
    };
    drafter("mtp_kv", kv_q8_layer);
    drafter("mtp_scale", kv_scale_layer);
    return out;
}

// ---- describe() (ARCH 3: pure - from the geometry, no allocation) ------------------------------------------

inline sm::ModelSpec empty_spec() {
    sm::ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "qwen4exp";
    return s;
}

inline sm::ModelSpec describe(const Geometry& geo, std::vector<StageRange> stages = {}, bool streamed = false) {
    using namespace strata::core;
    const ModelGeometry& g = geo.g;
    sm::ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = geo.architecture;
    s.info.name = geo.name;
    s.info.trained_context = geo.trained_context;
    s.info.vocab = g.n_vocab;
    s.info.layers = g.n_layers;

    // the caps (ARCH 3; QFN's today): a read runs beside decode (the ReadPipeline), a read in parts keeps
    // its lent room, a run of chunks pauses at a layer boundary (LIFE-5); pictures through the external
    // vision tower when the pack has one (cfg.vision gates it at the host); the K/V host tier (the
    // streaming window, --kv-resident); the parallel shapes the engine runs (the layer split across
    // cards, the CPU expert lane); the drafter is the MTP head; the Turbo features are the engine's own
    // names until P6 item 8's registry (generate.cpp's turbo_drop / turbo_skip).
    sm::Caps& c = s.caps;
    c.read_beside = true;
    c.keep_read = true;
    c.layer_pause = true;
    c.images = true;
    c.kv_host_tier = true;
    c.shares_context = true;
    c.parallel = {sm::ParallelMode::layer_split, sm::ParallelMode::cpu_lane};
    c.drafts = {sm::DraftKind::mtp};
    c.turbo = {"drop", "skip"};

    // the weights that must stay (the trunk's dense/shared, per layer) and the routed experts (every
    // trunk layer is MoE: n_expert routed experts a layer). 0 bytes here: a geometry has no tensors,
    // describe_config() sizes them (size_weights).
    if (g.n_layers > 0) {
        sm::WeightGroup w;
        w.name = "dense";
        w.bytes = 0;
        w.quant = "";   // mixed: the pack's own
        w.layers = sm::LayerRange{0, (int) g.n_layers};
        s.must.push_back(w);
    }
    if (g.n_expert > 0 && g.n_layers > 0) {
        sm::ExpertGroup e;
        e.layers = sm::LayerRange{0, (int) g.n_layers};
        e.n = (int) g.n_expert;
        e.bytes_per_expert = 0;
        e.quant = "";
        e.staging_bytes = 0;
        s.experts.push_back(e);
    }

    s.state = state_parts(geo, std::move(stages), streamed);
    s.point_every = 16384;   // (--prompt-cache-every's default)
    // SAGUARO_YARN_ELASTIC: a chat past it is at the YaRN level (SAGUARO_YARN_ELASTIC_THR as the engine reads it)
    s.long_from = geo.trained_context;
    if (const char* e = std::getenv("SAGUARO_YARN_ELASTIC_THR"); e != nullptr && std::atoll(e) > 0) s.long_from = std::atoll(e);
    s.det = sm::DeterminismClass::E1;
    s.answer_reserve = answer_reserve_cells(kFamily);
    return s;
}

// The dense bytes a card's share is made of: per trunk layer, the embedding, the head.
struct LayerBytes {
    std::vector<uint64_t> dense;
    uint64_t embd = 0, head = 0;
};

/// The weights' bytes, from the tensor tables of every shard.  must: the trunk's dense tensors ("dense"), the head and
/// the embedding ("head"), the in-file MTP layers ("drafter").  The experts: one group a layer (the
/// plan sums n x bytes_per_expert over the groups).  The per-layer embedding table is in neither (the engine reads it from RAM or the file); its bytes are returned.
inline uint64_t size_weights(const strata::GgufModel& m, const Geometry& geo, sm::ModelSpec& s, LayerBytes* lay = nullptr) {
    const strata::core::ModelGeometry& g = geo.g;
    const int64_t n = g.n_layers;
    uint64_t dense = 0, head = 0, drafter = 0, table = 0;
    std::vector<uint64_t> layer((size_t) n, 0);
    std::vector<std::string> quant((size_t) n);
    if (lay != nullptr) lay->dense.assign((size_t) n, 0);
    for (size_t i = 0; i < m.size(); ++i)
        for (const strata::TensorInfo& t : m.shard(i).tensors()) {
            const uint64_t b = strata::tensor_payload_bytes(t);
            if (t.name.rfind("per_layer_token_embd", 0) == 0) { table += b; continue; }
            if (t.name.rfind("blk.", 0) != 0) {
                head += b;
                if (lay != nullptr) (t.name.rfind("token_embd", 0) == 0 ? lay->embd : lay->head) += b;
                continue;
            }
            const int64_t l = std::atoll(t.name.c_str() + 4);
            if (l >= n) { drafter += b; continue; }
            if (t.name.find("_exps.") == std::string::npos) {
                dense += b;
                if (lay != nullptr) lay->dense[(size_t) l] += b;
                continue;
            }
            layer[(size_t) l] += b;
            std::string& q = quant[(size_t) l];
            if (q.find(t.type_name()) == std::string::npos) q += (q.empty() ? "" : "+") + std::string(t.type_name());
        }
    for (sm::WeightGroup& w : s.must)
        if (w.name == "dense") w.bytes = dense;
    if (head > 0) s.must.push_back({"head", head, "", {}});
    if (drafter > 0) s.must.push_back({"drafter", drafter, "", {(int) n, (int) (n + g.n_mtp_layers)}});
    if (g.n_expert > 0 && n > 0) {
        s.experts.clear();
        for (int64_t l = 0; l < n; ++l) {
            sm::ExpertGroup e;
            e.layers = {(int) l, (int) l + 1};
            e.n = (int) g.n_expert;
            e.bytes_per_expert = layer[(size_t) l] / (uint64_t) g.n_expert;
            e.quant = quant[(size_t) l];
            s.experts.push_back(e);
        }
    }
    return table;
}

/// The split is the load's to search (exec/split_search.hpp, once it sees each card's room and speed).
inline bool split_open(const sm::ModelConfig& cfg) {
    return cfg.devices.size() > 1 && (cfg.layout.empty() || cfg.layout == "auto" || cfg.layout == "layer-split");
}

/// The split's cuts for the config's cards: --layout "11,22,33" (the first layer of each later card, the engine's
/// --layer-split), else (split_open: until the load has searched) the layers by the cards' memory.  False: the text is no split of this model over these cards.
inline bool split_cuts(const sm::ModelConfig& cfg, int64_t n_layers, std::vector<int64_t>& cuts, std::string& err) {
    const size_t n = cfg.devices.size();
    cuts.clear();
    if (n < 2) return true;
    if (!split_open(cfg)) {
        size_t a = 0;
        bool ok = true;
        while (ok && a <= cfg.layout.size()) {
            const size_t b = std::min(cfg.layout.find(',', a), cfg.layout.size());
            const std::string t = cfg.layout.substr(a, b - a);
            ok = !t.empty() && t.size() < 9 && t.find_first_not_of("0123456789") == std::string::npos;
            if (ok) cuts.push_back(std::atoll(t.c_str()));
            a = b + 1;
        }
        ok = ok && cuts.size() == n - 1;
        for (size_t i = 0; ok && i < cuts.size(); ++i) ok = cuts[i] >= 2 && cuts[i] < n_layers && (i == 0 || cuts[i] > cuts[i - 1]);
        if (!ok)
            err = "the layout \"" + cfg.layout + "\" is no layer split over " + std::to_string(n) +
                  " cards: the first layer of each later card, rising from 2, below " + std::to_string(n_layers);
        return ok;
    }
    double total = 0, at = 0;
    std::vector<double> room(n, 1.0);
    if (cfg.topology.devices.size() == n)
        for (size_t i = 0; i < n; ++i) room[i] = std::max(1.0, (double) cfg.topology.devices[i].vram_bytes);
    for (const double r : room) total += r;
    for (size_t i = 0; i + 1 < n; ++i) {
        at += room[i];
        const int64_t lo = i == 0 ? 2 : cuts[i - 1] + 1;
        // (the drafter is one layer more, on the last card)
        cuts.push_back(std::clamp<int64_t>((int64_t) ((double) (n_layers + (cfg.drafter ? 1 : 0)) * at / total + 0.5), lo, n_layers - (int64_t) (n - 1 - i)));
    }
    return true;
}

/// The seats' K/V windows on the card of layers [begin, end): each grows with its chat in steps of 4096 cells up to the
/// window; counted: a first step for each chat, and one full window (`full`).  0: the K/V is not streamed.
inline uint64_t seat_window_bytes(const sm::ModelConfig& cfg, const Geometry& geo, int64_t begin, int64_t end, bool full = true) {
    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : geo.trained_context;
    if (cfg.kv_window <= 0 || cfg.kv_window >= ctx) return 0;
    uint64_t cell = 0;
    for (const sm::StatePart& p : state_parts(geo, {{begin, end, 0}}, true))
        if (p.name == "kv_q8" || p.name == "kv_scale") cell += p.bytes_per_cell;
    const uint64_t first = (uint64_t) std::min<int64_t>(4096, cfg.kv_window);
    return cell * ((full ? (uint64_t) cfg.kv_window : 0) + first * (uint64_t) std::max(1, cfg.parallel));
}

/// The cards' shares: the dense weights, the embedding on the first card, the head and the drafter on the last, the
/// experts a cache of what is left (none at the least: RAM has every one) - which the engine sizes itself, by the card's
/// free memory.
inline sm::Placement place_split(const sm::ModelConfig& cfg, const Geometry& geo, const std::vector<int64_t>& cuts,
                                 const LayerBytes& lay, const sm::ModelSpec& s) {
    sm::Placement p;
    p.layout = cuts.empty() ? "single" : "layer-split";
    const uint64_t chats = (uint64_t) std::max(1, cfg.parallel);
    const uint64_t steps = (600ull + 160 + 16 * std::min<uint64_t>(24, 4 * chats)) << 20;   // the windows, their graphs, the reserve
    p.logits_dev = cfg.devices.back();
    for (size_t st = 0; st <= cuts.size(); ++st) {
        sm::DevicePlace d;
        d.dev = cfg.devices[st];
        if (cfg.topology.devices.size() == cfg.devices.size()) d.numa = cfg.topology.devices[st].numa_node;
        d.layers = {(int) (st == 0 ? 0 : cuts[st - 1]), (int) (st < cuts.size() ? cuts[st] : geo.g.n_layers)};
        d.role = "stage " + std::to_string(st + 1) + " layers " + std::to_string(d.layers.begin) + "-" + std::to_string(d.layers.end - 1);
        for (int l = d.layers.begin; l < d.layers.end && (size_t) l < lay.dense.size(); ++l) d.weight_bytes += lay.dense[(size_t) l];
        if (st == 0) d.weight_bytes += lay.embd;
        d.work_bytes = steps + seat_window_bytes(cfg, geo, d.layers.begin, d.layers.end);
        if (st == cuts.size()) {
            d.weight_bytes += lay.head;
            if (cfg.drafter) {
                for (const sm::WeightGroup& w : s.must)
                    if (w.name == "drafter") d.weight_bytes += w.bytes;
                d.work_bytes += (chats + 1) * (64ull << 20);   // a seat's drafter
            }
        }
        for (const sm::ExpertGroup& e : s.experts) {
            if (e.layers.begin < d.layers.begin || e.layers.begin >= d.layers.end || e.bytes_per_expert == 0) continue;
            d.cache_slots += e.n;
            d.cache_slot_bytes = std::max(d.cache_slot_bytes, e.bytes_per_expert);
            p.expert_ram_bytes += (uint64_t) e.n * e.bytes_per_expert;
        }
        p.devices.push_back(d);
    }
    p.expert_ram_always = true;
    p.expert_ram_whole = true;   // (an expert on a card keeps its copy: the card can give it up at any time)
    p.expert_ram_pinned = true;
    p.notes.push_back("the engine sizes its windows and its expert cache into what each card has left");
    return p;
}

/// describe() over a config: the pack's geometry read, the spec declared; the empty spec on a pack that
/// will not read (ARCH 3: describe() is total). cfg.drafter false drops the drafter's part and the
/// drafts cap (Glimmer's pattern: the parts are in the layout either way - DRAFT-3 - the request offers
/// none).
inline sm::ModelSpec describe_config(const sm::ModelConfig& cfg) {
    Geometry geo;
    std::string err;
    try {
        if (!read_geometry(cfg.pack, geo, err)) return empty_spec();
    } catch (const std::exception&) {
        return empty_spec();
    }
    // (the K/V window below the context: ours is the streaming one, not the store's)
    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : geo.trained_context;
    const bool streamed = cfg.kv_window > 0 && cfg.kv_window < ctx;
    sm::ModelSpec s = describe(geo, {}, streamed);
    LayerBytes lay;
    try {
        (void) size_weights(strata::GgufModel::open(cfg.pack), geo, s, &lay);
    } catch (const std::exception&) {   // a shard is missing: declared unsized, the load names it
    }
    std::vector<int64_t> cuts;
    if (std::string why; !cfg.devices.empty() && split_cuts(cfg, geo.g.n_layers, cuts, why)) {   // (bind() names `why`)
        s.placement = place_split(cfg, geo, cuts, lay, s);
        std::vector<StageRange> stages;
        for (size_t i = 0; i <= cuts.size(); ++i)
            stages.push_back({i ? cuts[i - 1] : 0, i < cuts.size() ? cuts[i] : geo.g.n_layers, cfg.devices.at(i)});
        s.state = state_parts(geo, stages, streamed);
    }
    if (!cfg.mmproj.empty()) {   // the picture reader (qfn_tower.hpp), an external program on the first card
        sm::VisionSpec v;
        v.peak_bytes = kVisionLoan;
        v.tokens_per_picture = kPictureTokens;
        v.served = true;
        v.on_card = true;
        s.vision = v;
    }
    if (!cfg.drafter) {   // (the design's order keeps the drafter's parts last)
        s.caps.drafts.clear();
        while (!s.state.empty() && s.state.back().name.rfind("mtp_", 0) == 0) s.state.pop_back();
    }
    return s;
}

}  // namespace saguaro::model::qfn
