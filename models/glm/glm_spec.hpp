// models/glm/glm_spec.hpp - the GLM-5.3-Flash family's declaration (ref/ARCH-saguaro.md 3;
// PLAN-p7-glm-port-1 unit 1): the ModelSpec's seat for the glm5-next engine (the GGUF's arch string,
// "glm5-next" / unsloth's "glm5next"), the conversation's state parts declared (DRAFT-3: the drafter's
// included), and the pack's geometry read from the GGUF header under the engine's own keys
// (Glm5Geometry::from_gguf, src/core/glm_model.cu:511).
//
// Pure: no GPU, no engine, no allocation (ARCH 3's "describe() is pure - from the artifact + the host
// facts"). The engine's own Glm5Geometry lives inside glm_model.cu; this is the declaration's mirror of
// the keys it reads. The pack's sizing - the experts' and the weights' bytes from the tensors, the
// rings' from the engine's layout - is a later unit's (the unsized fields carry 0 until then, and
// describe() says so in the JSON).
//
// The KV arithmetic is the engine's own, re-derived here with its source cited:
//   latent row (F16)     = kv_lora * 2                          (glm_model.cu:978's K->row_bytes F16
//                                                                   branch; the latent cache holds kv_lora
//                                                                   halves per cell, glm_model.cu:602-604)
//   latent row (q8)      = kv_lora + kv_lora / 16               (maya::kernels::glmf::lat8_rec_bytes,
//                                                                   glm_fast.hpp:268 - the int8 latent with a
//                                                                   1/16 scale; SAGUARO_GLM_KV_INT8 + fast mode,
//                                                                   glm_model.cu:3884)
//   DSA layers           = the trunk's layers with head_count_kv != 0 (is_recr is head_count_kv == 0,
//                                                                   glm_model.hpp:102; the KDA layers carry the
//                                                                   recurrent state, glm_multi.cu:1238-1245)
//   indexer pool (cell)  = ceil(idx_key * 4 / idx_kpool) per DSA layer (the pooled keys are one idx_key x
//                                                                   F32 row per completed group of idx_kpool
//                                                                   positions: dsa_pool's pool_slot * pool_cap *
//                                                                   idx_key, glm_multi.cu:1234, the F32 row
//                                                                   glm_model.cu:2611's sizeof(float), the row
//                                                                   count glm_pool_rows_start's, glm_memory.hpp:401)
//   the whole model's per-position rows = the DSA layers' latent row (the KDA layers' state is the rings'
//                                                                   fixed part, not a row a position)
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "saguaro/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::model::glm {

// ---- the geometry (the facts describe() needs; every field the pack sizes carries 0 until the later unit) ----

struct Geometry {
    // identity (the GGUF's general.architecture; the engine runs the glm5-next arch, two spellings)
    std::string family = "glm";
    std::string architecture = "glm5-next";
    std::string name;                    // the pack's name (the folder's)
    int64_t trained_context = 0;         // context_length (0: the file names none)
    int64_t vocab = 0;                   // vocab_size
    int layers = 0;                      // the trunk (trunk_block_count, else block_count - nextn)
    int nextn = 0;                       // nextn_predict_layers (the MTP block inside block_count)
    // attention / KV geometry (the GGUF's keys)
    int n_embd = 0;                      // embedding_length
    int n_head = 0;                      // attention.head_count (d_inner = kda_head_dim * n_head)
    int kv_lora = 0;                     // attention.kv_lora_rank (the latent cache row)
    int qk_nope = 0;                     // attention.key_length_mla
    int v_head = 0;                      // attention.value_length_mla
    int kda_head_dim = 0;                // kda.head_dim
    int d_conv = 0;                      // ssm.conv_kernel
    int idx_key = 0;                     // attention.indexer.key_length (the pooled keys' row width)
    int idx_kpool = 0;                   // attention.indexer.kpool (a pool row per completed group of this many)
    int q_lora = 1536, idx_heads = 32, idx_select_tail = 1;   // (these and n_ff_dense size buffers only; the engine's defaults)
    int idx_top_k = 0;                   // attention.indexer.top_k (the contract: top_k % kpool == 0)
    int hc = 0;                          // hyper_connection.count (the residual pair's streams; the engine pins 4)
    std::vector<int> head_kv;            // attention.head_count_kv per layer; 0 marks a KDA (recurrent) layer
    int dsa_layers() const {             // (the trunk's DSA layers - is_recr is head_count_kv == 0)
        int n = 0;
        for (int il = 0; il < layers; ++il)
            if (il < (int) head_kv.size() && head_kv[(size_t) il] != 0) ++n;
        return n;
    }
    int recr_layers() const { return layers - dsa_layers(); }
    int d_inner() const { return kda_head_dim * n_head; }
    bool kv_q8 = false;                  // the latent rows' 8-bit layout (SAGUARO_GLM_KV_INT8 + fast mode,
                                         // glm_model.cu:3884; 0: F16 - the declaration's seat until the plan reads it)
    // the routed experts (the pack's tensors size them - the later unit; 0 until then)
    int n_experts = 0;                   // expert_count
    int experts_per_token = 0;           // expert_used_count
    int n_ff_exp = 0;                    // expert_feed_forward_length
    int n_ff_dense = 12288;              // feed_forward_length
    int n_shared = 0;                    // expert_shared_count
    int dense_layers = 0;                // leading_dense_block_count (the leading dense layers)
    int64_t expert_bytes = 0;            // one routed expert's bytes (the engine sizes them per layer)
    std::string expert_quant;            // the pack's expert types (ggml's Q4_K / Q8_0 / BF16 - per tensor)
    int64_t expert_staging_bytes = 0;    // the pinned staging the upload needs per expert (must(h, node)'s share)
    // the dense weights (the pack's tensors size them - the later unit; 0 until then)
    int64_t weights_bytes_per_layer = 0;
    // the conversation's state
    int64_t rings_fixed_bytes = 0;       // the fixed state the engine's layout sizes: the residual pair
                                         // (2 * hc * n_embd * 4), the KDA layers' S + conv history
                                         // (recr * (d_inner * kda_head_dim + 3 * d_inner * (d_conv - 1)) * 4),
                                         // and the indexer's ik/ig rings (dsa * 2 * idx_key * ik_ring * 4,
                                         // ik_ring = min(ctx, 8256) - a plan fact, glm_multi.cu:1224). 0 until
                                         // the later unit's layout reader (the ring's bound is the context's).
    bool has_drafter = false;            // the MTP / NextN block (nextn > 0; its DSA cache rides with the
                                         // conversation, glm_multi.cu:1236's dsa(mtp_il_))
    // scratch + vision
    int64_t scratch_bytes_per_slot = 0;  // per (row, token) slot's scratch estimate (the engine's arena's
                                         // carve is a plan fact)
    bool vision = false;                 // the pack carries a vision tower. The main GGUF declares none (the
                                         // tower is the separate mmproj file, families/glm.py's VISION), so
                                         // unit 1 leaves it false; the later unit's pack reader confirms the
                                         // mmproj and sets it (caps.images follows).
    int64_t vision_peak_bytes = 0;       // the tower's peak at its max input (D-031; the later unit sizes it)
    int vision_tokens_per_picture = 1;
};

// ---- the KV row arithmetic (the engine's, re-derived with the sources cited above) ---------------------------

// The latent cache's row of one position, one DSA layer: F16 (kv_lora halves - the engine's default, the
// nope-only MLA holding the bare latent) or the 8-bit layout (lat8_rec_bytes, SAGUARO_GLM_KV_INT8).
constexpr uint64_t kv_row_bytes(const Geometry& g) {
    if (g.kv_lora <= 0) return 0;
    if (!g.kv_q8) return (uint64_t) g.kv_lora * 2;             // (glm_model.cu:978's F16 branch)
    return (uint64_t) g.kv_lora + (uint64_t) g.kv_lora / 16;    // (lat8_rec_bytes, glm_fast.hpp:268)
}

// The indexer's pooled keys' bytes of one position of one DSA layer: one idx_key x F32 row per completed
// group of idx_kpool positions, rounded up (the pool's rows, glm_memory.hpp:401's glm_pool_rows_start).
constexpr uint64_t pool_row_bytes(const Geometry& g) {
    if (g.idx_key <= 0 || g.idx_kpool <= 0) return 0;
    const uint64_t row = (uint64_t) g.idx_key * 4;              // (pool_b = 4: the pooled keys are F32,
                                                                //  glm_model.cu:2611's sizeof(float))
    return (row + (uint64_t) g.idx_kpool - 1) / (uint64_t) g.idx_kpool;
}

// The conversation's K/V bytes per position: the DSA layers' latent rows (the KDA layers' recurrent state
// is the rings' fixed part, not a row a position).
inline uint64_t kv_bytes_per_cell(const Geometry& g) {
    return (uint64_t) g.dsa_layers() * kv_row_bytes(g);
}

// The conversation's indexer bytes per position: the same DSA count over the pooled keys.
inline uint64_t indexer_bytes_per_cell(const Geometry& g) {
    return (uint64_t) g.dsa_layers() * pool_row_bytes(g);
}

// ---- the answer_reserve (D-001: compiled per family; the table's row is the source, never a setting) -------

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // the table carries every family today ("glm" -> 32768); the fallback keeps describe() total
}

// ---- describe() (ARCH 3: pure - from the geometry, no allocation) ------------------------------------------

inline ModelSpec describe(const Geometry& g) {
    ModelSpec s;
    s.info.family = g.family;
    s.info.architecture = g.architecture;
    s.info.name = g.name;
    s.info.trained_context = g.trained_context;
    s.info.vocab = g.vocab;
    s.info.layers = g.layers;

    // the caps (ARCH 3; GLM's today): a read MAY run beside decode (ARCH 19's read-beside - the engine's
    // bl1 own-stream read, now the host's decision, PLAN-p7-glm-port-1's "read-beside through the host's
    // path"); a picture's tower the separate mmproj the pack carries (unit 1: false until the reader
    // confirms it); the K/V host tier IS the conversation's latent rows (the KV streaming's pinned host
    // rows + residency maps, glm_model.cu's kv_stream - not the experts' tier as on DS4); the parallel
    // shapes the engine runs (the layer split over bounds, the CPU expert lane - the head's half is an
    // internal split, not a declared mode); the drafter is the MTP / NextN block (DraftKind::mtp - the
    // pack's DFlash2 drafter has no DraftKind in the interface's enum, a REPORT open question: whether it
    // maps to dflash or the enum grows); the Turbo features are today's keys' names until P6 item 8's
    // registry (none declared yet).
    Caps& c = s.caps;
    c.read_beside = true;
    c.keep_read = true;
    c.layer_pause = true;
    c.images = g.vision;
    c.kv_host_tier = true;
    c.parallel = {ParallelMode::layer_split, ParallelMode::cpu_lane};
    c.drafts = {DraftKind::mtp};
    c.turbo = {};

    // the weights that must stay (the trunk's dense/shared, per layer) and the routed experts (the MoE
    // layers past the leading dense ones).  Unsized (0 bytes: the later unit's pack reader sizes them
    // from the tensors) the group is still declared - the shape is the declaration's - with its bytes 0.
    if (g.layers > 0) {
        WeightGroup w;
        w.name = "dense";
        w.bytes = (uint64_t) std::max<int64_t>(0, g.weights_bytes_per_layer);
        w.quant = "";   // (the pack's per-tensor ggml types - the later unit's reader names them)
        w.layers = LayerRange{0, g.layers};
        s.must.push_back(w);
    }
    if (g.n_experts > 0 && g.layers > g.dense_layers) {
        ExpertGroup e;
        e.layers = LayerRange{g.dense_layers, g.layers};
        e.n = g.n_experts;
        e.bytes_per_expert = (uint64_t) std::max<int64_t>(0, g.expert_bytes);
        e.quant = g.expert_quant;
        e.staging_bytes = (uint64_t) std::max<int64_t>(0, g.expert_staging_bytes);
        s.experts.push_back(e);
    }

    // the conversation's state (DRAFT-3: the drafter's parts declared with it).  The latent rows and the
    // indexer's pooled keys are the DSA layers' per-position cells (the elastic reservations' cells today,
    // the claim's cells from the later unit); the rings are the fixed state the engine's layout sizes (the
    // residual pair, the KDA layers' S + conv history, the indexer's ik/ig rings - a plan fact: ik_ring is
    // min(ctx, 8256)); the MTP block's latent row rides with the conversation (its own DSA cache,
    // glm_multi.cu:1236's dsa(mtp_il_) - it stands on the head's GPU alone).
    {
        StatePart kv;
        kv.name = "kv";
        kv.tiers = Tier::both;   // (the KV streaming: the newest positions in the VRAM ring, every position's
                                 //  in pinned host memory - glm_model.cu's kv_stream / kv_resident_cells)
        kv.bytes_per_cell = kv_bytes_per_cell(g);
        kv.fixed_bytes = 0;
        kv.layers = LayerRange{0, g.layers};
        s.state.push_back(kv);
    }
    {
        StatePart ix;
        ix.name = "indexer";
        ix.tiers = Tier::vram;   // (the pooled keys live in VRAM and grow with the conversation rather than
                                 //  go to the host tier - the side arena pool_x_, glm_multi.cu:1171-1172)
        ix.bytes_per_cell = indexer_bytes_per_cell(g);
        ix.fixed_bytes = 0;
        ix.layers = LayerRange{0, g.layers};
        s.state.push_back(ix);
    }
    {
        StatePart rings;
        rings.name = "rings";
        rings.tiers = Tier::vram;   // (the engine allocates the fixed state on the GPUs - the state arena's
                                    //  residual / KDA / ring rows; the snapshots' pinned host rows are the
                                    //  save's, not the conversation's state's)
        rings.bytes_per_cell = 0;
        rings.fixed_bytes = (uint64_t) std::max<int64_t>(0, g.rings_fixed_bytes);
        rings.layers = LayerRange{0, g.layers};
        rings.numa = NumaAffinity{};   // -1: the runtime places it on the node of its device (CTX-3a)
        s.state.push_back(rings);
    }
    if (g.has_drafter) {
        StatePart dr;
        dr.name = "drafter";
        dr.tiers = Tier::vram;   // (the MTP block stands on the head's GPU alone)
        dr.bytes_per_cell = kv_row_bytes(g);   // (the block's own latent row of one position - its DSA cache,
                                               //  glm_multi.cu:1236)
        dr.fixed_bytes = 0;
        dr.layers = LayerRange{0, g.layers};
        s.state.push_back(dr);
    }

    // the scratch (ARCH 3's ScratchFn: bytes for a StepShape per device; unit 1's estimate is the
    // per-slot figure times the shape's slots - the engine's own scratch sizing stays the engine's
    // until the later units' planner sizing)
    const int64_t per_slot = std::max<int64_t>(0, g.scratch_bytes_per_slot);
    s.scratch = [per_slot](const StepShape& shape) {
        return (uint64_t) std::max(1, shape.rows) * (uint64_t) std::max(1, shape.width) * (uint64_t) per_slot;
    };

    if (g.vision) {
        VisionSpec v;
        v.peak_bytes = (uint64_t) std::max<int64_t>(0, g.vision_peak_bytes);
        v.tokens_per_picture = g.vision_tokens_per_picture;
        s.vision = v;
    }

    s.det = DeterminismClass::E1;   // GLM is E1: placement-variant (the layer split's bounds move the sums'
                                    //  order, the result stays within the class's bar; G2's KL floor measured
                                    //  per class)
    s.answer_reserve = answer_reserve_cells(g.family);
    return s;
}

// ---- the pack's geometry (the GGUF header's glm5-next.* / glm5next.* keys) ---------------------------------

// The metadata map's value for a key, or nullptr (the map is GgufFile::metadata()'s).
inline const maya::MetaValue* find_meta(const std::map<std::string, maya::MetaValue>& meta,
                                        const std::string& key) {
    auto it = meta.find(key);
    return it == meta.end() ? nullptr : &it->second;
}

// One metadata value as the engine's from_gguf reads it: an array's first item, else the number (the
// engine's num lambda, glm_model.cu:515-525). def + false when the key is absent.
inline double gguf_num(const std::map<std::string, maya::MetaValue>& meta, const std::string& key,
                       double def, bool& found) {
    const auto* v = find_meta(meta, key);
    if (v == nullptr) return def;
    found = true;
    if (v->type == maya::MetaType::ARRAY) {
        if (v->items.empty() || !v->items[0].is_num()) return def;
        return v->items[0].num();
    }
    if (!v->is_num()) return def;
    return v->num();
}

// The geometry from a GGUF header's metadata + tensor directory, under the engine's own keys
// (Glm5Geometry::from_gguf, glm_model.cu:511-623).  Pure: the caller opens the file.  err names the first
// key the pack lacks or the contract the GGUF breaks (the engine's refusals, re-derived).
inline bool fill_geometry(const std::map<std::string, maya::MetaValue>& meta,
                          const std::vector<maya::TensorInfo>& tensors, Geometry& g, std::string& err) {
    (void) tensors;   // (the trunk / expert counts come from the metadata; the tensor directory sizes the
                      //  bytes - the later unit's pack reader)
    // the two spellings in the wild: llama.cpp's "glm5-next" and unsloth's "glm5next" - the key PREFIX
    // follows the file's own arch string, detected once (glm_model.cu:512-514)
    const auto* arch = find_meta(meta, "general.architecture");
    const bool unsloth = arch != nullptr && arch->s == "glm5next";
    if (arch != nullptr && !unsloth && arch->s != "glm5-next") {
        err = "glm: the pack's general.architecture is \"" + arch->s + "\", not glm5-next";
        return false;
    }
    g.architecture = "glm5-next";
    const std::string p = unsloth ? "glm5next." : "glm5-next.";

    bool found = false;
    double v = 0;
    auto need = [&](const std::string& key, int& dst, const char* what) -> bool {
        found = false;
        v = gguf_num(meta, p + key, 0, found);
        if (!found) { err = std::string("glm: the pack's GGUF lacks ") + p + key + " (" + what + ")"; return false; }
        dst = (int) v;
        return true;
    };
    if (!need("embedding_length", g.n_embd, "the width")) return false;
    if (!need("attention.head_count", g.n_head, "the heads")) return false;
    if (!need("attention.kv_lora_rank", g.kv_lora, "the latent rank")) return false;
    if (!need("kda.head_dim", g.kda_head_dim, "the KDA head dim")) return false;
    if (!need("ssm.conv_kernel", g.d_conv, "the conv kernel")) return false;
    if (!need("attention.indexer.key_length", g.idx_key, "the indexer key")) return false;
    if (!need("attention.indexer.kpool", g.idx_kpool, "the indexer k-pool")) return false;
    if (!need("attention.indexer.top_k", g.idx_top_k, "the indexer top_k")) return false;
    if (!need("hyper_connection.count", g.hc, "the hyper-connections")) return false;
    if (!need("expert_count", g.n_experts, "the experts")) return false;
    if (!need("expert_used_count", g.experts_per_token, "the experts a token")) return false;
    if (!need("expert_feed_forward_length", g.n_ff_exp, "the expert width")) return false;
    if (!need("leading_dense_block_count", g.dense_layers, "the dense lead")) return false;

    bool has_ctx = false;   // (a file that names none leaves 0)
    g.trained_context = (int64_t) gguf_num(meta, p + "context_length", 0, has_ctx);
    found = false;
    g.vocab = (int) gguf_num(meta, p + "vocab_size", 0, found);
    if (!found) { err = "glm: the pack's GGUF lacks " + p + "vocab_size"; return false; }

    // the trunk vs the NextN/MTP block: some converters emit an explicit trunk_block_count, others count
    // the MTP layer inside block_count (glm_model.cu:538-544)
    found = false;
    const int block_count = (int) gguf_num(meta, p + "block_count", 0, found);
    if (!found) { err = "glm: the pack's GGUF lacks " + p + "block_count"; return false; }
    g.nextn = (int) gguf_num(meta, p + "nextn_predict_layers", 0, found);
    const int trunk_explicit = (int) gguf_num(meta, p + "trunk_block_count", 0, found);
    g.layers = trunk_explicit > 0 ? trunk_explicit : block_count - g.nextn;
    if (g.layers <= 0) { err = "glm: the pack's block_count names no trunk layer"; return false; }
    g.has_drafter = g.nextn > 0;

    // the per-layer head_count_kv array: 0 marks a KDA (recurrent) layer (glm_model.cu:574-576). The array
    // counts ALL blocks (the NextN layer included); the trunk uses the first g.layers entries.
    g.head_kv.assign((size_t) g.layers, 0);
    if (const auto* hk = find_meta(meta, p + "attention.head_count_kv")) {
        if (hk->type == maya::MetaType::ARRAY) {
            for (int i = 0; i < g.layers; ++i)
                if ((int) hk->items.size() > i) g.head_kv[(size_t) i] = (int) hk->items[(size_t) i].u;
        } else if (hk->is_num()) {
            std::fill(g.head_kv.begin(), g.head_kv.end(), (int) hk->u);
        }
    }
    // a head_count_kv of 0 on every layer would mean no DSA layer at all (no KV to stream) - the arch
    // always has some; refuse the degenerate header rather than declare a model with no attention
    if (g.dsa_layers() == 0) { err = "glm: the pack's head_count_kv marks no DSA layer"; return false; }

    // the engine's contract checks, re-derived (glm_model.cu:593-621): the k-pool indexer's shape, the
    // nope-MLA's qk_nope == v_head, the pinned hc == 4
    g.qk_nope = (int) gguf_num(meta, p + "attention.key_length_mla", 256, found);
    g.v_head = (int) gguf_num(meta, p + "attention.value_length_mla", 256, found);
    g.q_lora = (int) gguf_num(meta, p + "attention.q_lora_rank", g.q_lora, found);
    g.idx_heads = (int) gguf_num(meta, p + "attention.indexer.head_count", g.idx_heads, found);
    g.idx_select_tail = (int) gguf_num(meta, p + "attention.indexer.kpool_select_tail", g.idx_select_tail, found);
    g.n_ff_dense = (int) gguf_num(meta, p + "feed_forward_length", g.n_ff_dense, found);
    if (g.idx_kpool <= 1 || g.idx_top_k % g.idx_kpool != 0) {
        err = "glm: the k-pool indexer requires kpool > 1 and top_k % kpool == 0";
        return false;
    }
    if (g.qk_nope != g.v_head) {
        err = "glm: this runner assumes the released nope-MLA (qk_nope == v_head)";
        return false;
    }
    if (g.hc != 4) {
        err = "glm: hc != 4 is not supported (the mHC kernels pin 4 streams)";
        return false;
    }
    return true;
}

// The pack's first GGUF shard's geometry. The pack is a folder of GGUF shards (the header - the metadata
// and the tensor directory - sits in shard 1, the -00001-of- file, glm_model.cu:70-71), or a single
// .gguf. Pure host: opens the file, reads the header, no GPU, no engine.
inline Geometry geometry_from_gguf(const std::string& pack, std::string& err) {
    Geometry g;
    std::string path = pack;
    std::error_code ec;
    if (std::filesystem::is_directory(pack, ec)) {
        // the shards in order; the header is in the first (the -00001-of- file sorts first)
        std::vector<std::string> shards;
        for (const auto& e : std::filesystem::directory_iterator(pack, ec)) {
            if (!e.is_regular_file()) continue;
            if (e.path().extension() != ".gguf") continue;
            shards.push_back(e.path().string());
        }
        if (shards.empty()) { err = pack + ": no .gguf shard in the pack"; return g; }
        std::sort(shards.begin(), shards.end());
        path = shards.front();
    } else if (!std::filesystem::exists(pack, ec)) {
        err = pack + ": not found (run tools/iq_pack.py, or name the GGUF)";
        return g;
    }
    try {
        maya::GgufFile f(path);
        if (!fill_geometry(f.metadata(), f.tensors(), g, err)) return Geometry{};
    } catch (const std::exception& ex) {
        err = path + ": " + ex.what();
        return Geometry{};
    }
    // the pack's name: the folder's (a sharded pack) or the file's stem (a single GGUF - the .gguf is the
    // artifact's suffix, not the pack's name)
    g.name = pack.empty() ? "" : [&] {
        std::string d = pack;
        while (!d.empty() && d.back() == '/') d.pop_back();
        std::string base = d.substr(d.find_last_of('/') + 1);
        if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0)
            base.erase(base.size() - 5);
        return base;
    }();
    return g;
}

// ---- the JSON (ARCH 3's `--describe <pack>` prints the ModelSpec as JSON; the later unit's CLI prints this) --

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else if ((unsigned char) c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned char) c);
            o += buf;
        } else o += c;
    }
    return o;
}

inline std::string to_json(const ModelSpec& s) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"family\": \"" << json_escape(s.info.family) << "\",\n";
    o << "  \"architecture\": \"" << json_escape(s.info.architecture) << "\",\n";
    o << "  \"name\": \"" << json_escape(s.info.name) << "\",\n";
    o << "  \"trained_context\": " << s.info.trained_context << ",\n";
    o << "  \"vocab\": " << s.info.vocab << ",\n";
    o << "  \"layers\": " << s.info.layers << ",\n";
    o << "  \"det\": \"" << (s.det == DeterminismClass::E0 ? "E0" : "E1") << "\",\n";
    o << "  \"answer_reserve\": " << s.answer_reserve << ",\n";
    o << "  \"caps\": {\"read_beside\": " << (s.caps.read_beside ? "true" : "false")
      << ", \"keep_read\": " << (s.caps.keep_read ? "true" : "false")
      << ", \"layer_pause\": " << (s.caps.layer_pause ? "true" : "false")
      << ", \"images\": " << (s.caps.images ? "true" : "false")
      << ", \"kv_host_tier\": " << (s.caps.kv_host_tier ? "true" : "false") << "},\n";
    o << "  \"must\": [\n";
    for (size_t i = 0; i < s.must.size(); ++i) {
        const WeightGroup& w = s.must[i];
        o << "    {\"name\": \"" << json_escape(w.name) << "\", \"bytes\": " << w.bytes
          << ", \"quant\": \"" << json_escape(w.quant) << "\", \"layers\": [" << w.layers.begin << ", "
          << w.layers.end << "]}";
        o << (i + 1 < s.must.size() ? "," : "") << "\n";
    }
    o << "  ],\n";
    o << "  \"experts\": [\n";
    for (size_t i = 0; i < s.experts.size(); ++i) {
        const ExpertGroup& e = s.experts[i];
        o << "    {\"layers\": [" << e.layers.begin << ", " << e.layers.end << "], \"n\": " << e.n
          << ", \"bytes_per_expert\": " << e.bytes_per_expert << ", \"quant\": \"" << json_escape(e.quant)
          << "\", \"staging_bytes\": " << e.staging_bytes << "}";
        o << (i + 1 < s.experts.size() ? "," : "") << "\n";
    }
    o << "  ],\n";
    o << "  \"state\": [\n";
    for (size_t i = 0; i < s.state.size(); ++i) {
        const StatePart& p = s.state[i];
        o << "    {\"name\": \"" << json_escape(p.name) << "\", \"tiers\": \""
          << (p.tiers == Tier::vram ? "vram" : p.tiers == Tier::host ? "host" : "both")
          << "\", \"bytes_per_cell\": " << p.bytes_per_cell << ", \"fixed_bytes\": " << p.fixed_bytes
          << ", \"layers\": [" << p.layers.begin << ", " << p.layers.end << "], \"numa_node\": "
          << p.numa.node << "}";
        o << (i + 1 < s.state.size() ? "," : "") << "\n";
    }
    o << "  ]\n";
    if (s.vision)
        o << "  ,\"vision\": {\"peak_bytes\": " << s.vision->peak_bytes << ", \"tokens_per_picture\": "
          << s.vision->tokens_per_picture << "}\n";
    o << "}\n";
    return o.str();
}

}  // namespace saguaro::model::glm