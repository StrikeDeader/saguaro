// models/ds4/ds4_spec.hpp - the DS4 family's declaration (ref/ARCH-saguaro.md 3; PLAN-p7-ds4-port-1
// unit 1): the ModelSpec's seat for DeepSeek-V4.1-Flash + ERNIE-5.5 (the ds4 engine's two archs), the
// conversation's state parts declared (DRAFT-3: the drafter's included), and the pack's text geometry
// read from <pack>/ds4.txt (tools/ds4/pack.py's `key value` lines - the same parse the engine's Pack
// does, ds4_model.cu's Pack::load).
//
// Pure: no GPU, no engine, no allocation (ARCH 3's "describe() is pure - from the artifact + the host
// facts"). The engine's own Geo lives inside ds4_model.cu; unit 2's --describe/--plan reads a pack and
// fills this in (the pack's sizing - the experts' bytes from the tensors, the rings' from the engine's
// layout - is unit 2's; the unsized fields carry 0 until then, and describe() says so in the JSON).
//
// The KV arithmetic is the engine's own, re-derived here with its source cited:
//   ckv row = kv_row_bytes(kKvFp4, head_dim)        (ds4_kernels.cuh:33 - the compressed KV's FP4 rows)
//   ik  row = kv_row_bytes(kKvFp4p, index_head_dim) (ds4_kernels.cuh:33 - the index keys' FP4 rows)
//   per source, bytes/cell = ceil(row / max(1, ratio))  (the engine's (upto / ratio) * row, ds4_model.cu's
//   kv_hash path; a ratio <= 0 is no compressed source - ERNIE's MLA entry, Geo::from's ratios[il] = 0)
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::model::ds4 {

// ---- the geometry (the facts describe() needs; every field the pack sizes carries 0 until unit 2) ---------

struct Geometry {
    // identity (ds4.txt's keys; ERNIE-5.5 rides the same engine as arch "ernie55")
    std::string family = "ds4";
    std::string architecture = "deepseek-v4.1-flash";
    std::string name;                    // the pack's name (the folder's)
    int64_t trained_context = 0;         // rope_scaling.original_max_position_embeddings
    int64_t vocab = 0;                   // vocab_size
    int layers = 0;                      // num_hidden_layers
    // attention / KV geometry
    int head_dim = 0;                    // head_dim (the compressed KV's row width)
    int index_head_dim = 0;              // index_head_dim (the index keys' row width)
    std::vector<int> kv_source_layers;   // kv_source_layer_ids
    std::vector<int> index_source_layers; // index_source_layer_ids
    std::vector<int> compress_ratios;    // compress_ratios, per layer (a ratio <= 0: no compressed source)
    // the routed experts (the pack's tensors size them - unit 2; 0 until then)
    int n_experts = 0;                   // n_routed_experts
    int experts_per_token = 0;           // num_experts_per_tok
    int dense_layers = 0;                // first_k_dense_replace (the leading dense layers)
    int64_t expert_bytes = 0;            // one routed expert's bytes
    std::string expert_quant;            // the pack's expert quant
    int64_t expert_staging_bytes = 0;    // the pinned staging the upload needs per expert (must(h, node)'s share)
    // the dense weights (the pack's tensors size them - unit 2; 0 until then)
    int64_t weights_bytes_per_layer = 0;
    std::string weights_quant = "BF16";
    // the conversation's state
    int64_t rings_fixed_bytes = 0;       // the window rings + the compressors' partial groups (bounded; the engine's layout sizes them)
    bool has_drafter = false;            // the DSpark blocks (dspark_block_size > 0; the tensors confirm - unit 2)
    int64_t drafter_bytes_per_cell = 0;  // the blocks' own rows per position
    int64_t drafter_fixed_bytes = 0;     // the blocks' rings (bounded)
    // scratch + vision
    int64_t scratch_bytes_per_slot = 0;  // per (row, token) slot's scratch estimate
    bool vision = false;                 // the pack carries a vision tower (vision.* keys / image_token_id)
    int64_t vision_peak_bytes = 0;       // the tower's peak at its max input (D-031; unit 2 sizes it)
    int vision_tokens_per_picture = 1;
};

// ---- the KV row arithmetic (the engine's, ds4_kernels.cuh:33's kv_row_bytes re-derived) ------------------

// The compressed KV's row (kKvFp4: d/2 bytes of E2M1 codes, then d/16 E4M3 scales, padded to 16) and the
// index keys' row (kKvFp4p: d/2 codes, then d/32 UE8M0 scales, padded to 16).
constexpr uint64_t ckv_row_bytes(int d) {
    return d <= 0 ? 0 : ((uint64_t) d / 2 + (uint64_t) d / 16 + 15) / 16 * 16;
}
constexpr uint64_t ik_row_bytes(int d) {
    return d <= 0 ? 0 : ((uint64_t) d / 2 + (uint64_t) d / 32 + 15) / 16 * 16;
}

// The per-source ratio the engine would use for layer `il` (ratios out of range: 1; <= 0: no compressed
// source - the caller skips it).
inline int ratio_at(const std::vector<int>& ratios, int il) {
    return il >= 0 && il < (int) ratios.size() ? ratios[(size_t) il] : 1;
}

// The conversation's K/V bytes per position: the sum over the source layers of ceil(row / ratio).
inline uint64_t kv_bytes_per_cell(const Geometry& g) {
    uint64_t total = 0;
    const uint64_t row = ckv_row_bytes(g.head_dim);
    for (int il : g.kv_source_layers) {
        const int r = ratio_at(g.compress_ratios, il);
        if (r <= 0) continue;
        total += (row + (uint64_t) r - 1) / (uint64_t) r;
    }
    return total;
}

// The conversation's index-key bytes per position (the same arithmetic over the index sources).
inline uint64_t index_bytes_per_cell(const Geometry& g) {
    uint64_t total = 0;
    const uint64_t row = ik_row_bytes(g.index_head_dim);
    for (int il : g.index_source_layers) {
        const int r = ratio_at(g.compress_ratios, il);
        if (r <= 0) continue;
        total += (row + (uint64_t) r - 1) / (uint64_t) r;
    }
    return total;
}

// ---- the answer_reserve (D-001: compiled per family; the table's row is the source, never a setting) -------

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // the table carries every family today; the fallback keeps describe() total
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

    // the caps (ARCH 3; DS4's today): a read runs beside decode (DS4_READER, on by default since
    // 1.3.10), a read in parts keeps its lent room (feed_plan/feed_part), a run of chunks pauses at a
    // layer boundary (set_yield / DS4_LAYER_YIELD); no host K/V tier (the RAM store is the experts'
    // tier, not the conversations'); the parallel shapes the engine runs (layer split, TP, EP pairs,
    // the CPU lane); the drafter is the DSpark blocks (their mtp.* tensors; the kind is dspark, ARCH
    // 3's DraftKind); the Turbo features are today's GEN keys' names until P6 item 8's registry.
    Caps& c = s.caps;
    c.read_beside = true;
    c.keep_read = true;
    c.layer_pause = true;
    c.images = g.vision;
    c.kv_host_tier = false;
    c.parallel = {ParallelMode::layer_split, ParallelMode::tp, ParallelMode::ep, ParallelMode::cpu_lane};
    c.drafts = {DraftKind::dspark};
    c.turbo = {"drop", "skip"};

    // the weights that must stay (the trunk's dense/shared, per layer) and the routed experts (the MoE
    // layers past the leading dense ones).  Unsized (0 bytes: unit 2's pack reader sizes them) the
    // group is still declared - the shape is the declaration's - with its bytes 0.
    if (g.layers > 0) {
        WeightGroup w;
        w.name = "dense";
        w.bytes = (uint64_t) std::max<int64_t>(0, g.weights_bytes_per_layer);
        w.quant = g.weights_quant;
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

    // the conversation's state (DRAFT-3: the drafter's parts declared with it).  The KV and the index
    // keys are the compressed rows' cells (the elastic pool's granules today, the claim's cells from
    // unit 2); the rings are the bounded checkpoint state on the host (CTX-3a: on the device's node);
    // the drafter's blocks ride with the conversation (their VRAM experts move onto Residency, unit 3).
    {
        StatePart kv;
        kv.name = "kv";
        kv.tiers = Tier::vram;
        kv.bytes_per_cell = kv_bytes_per_cell(g);
        kv.fixed_bytes = 0;
        kv.layers = LayerRange{0, g.layers};
        s.state.push_back(kv);
    }
    {
        StatePart ik;
        ik.name = "index_keys";
        ik.tiers = Tier::vram;
        ik.bytes_per_cell = index_bytes_per_cell(g);
        ik.fixed_bytes = 0;
        ik.layers = LayerRange{0, g.layers};
        s.state.push_back(ik);
    }
    {
        StatePart rings;
        rings.name = "rings";
        rings.tiers = Tier::host;
        rings.bytes_per_cell = 0;
        rings.fixed_bytes = (uint64_t) std::max<int64_t>(0, g.rings_fixed_bytes);
        rings.layers = LayerRange{0, g.layers};
        rings.numa = NumaAffinity{};   // -1: the runtime places it on the node of its device (CTX-3a)
        s.state.push_back(rings);
    }
    if (g.has_drafter) {
        // GL1's StatePart rule: a part is fixed (bytes_per_cell 0) or per cell (fixed_bytes 0), never
        // both - the DSpark blocks have both shapes, so they declare two parts (the interface commit
        // a2a003652's row): the blocks' own rows per position, and the blocks' rings (bounded, like
        // the conversation's rings - on the host, CTX-3a).
        StatePart dr;
        dr.name = "drafter";
        dr.tiers = Tier::both;
        dr.bytes_per_cell = (uint64_t) std::max<int64_t>(0, g.drafter_bytes_per_cell);
        dr.fixed_bytes = 0;
        dr.layers = LayerRange{0, g.layers};
        s.state.push_back(dr);
        StatePart drr;
        drr.name = "drafter_rings";
        drr.tiers = Tier::host;
        drr.bytes_per_cell = 0;
        drr.fixed_bytes = (uint64_t) std::max<int64_t>(0, g.drafter_fixed_bytes);
        drr.layers = LayerRange{0, g.layers};
        drr.numa = NumaAffinity{};   // -1: the runtime places it on the node of its device (CTX-3a)
        s.state.push_back(drr);
    }

    // the scratch (ARCH 3's ScratchFn: bytes for a StepShape per device; unit 1's estimate is the
    // per-slot figure times the shape's slots - the engine's own scratch sizing stays the engine's
    // until units 2-3's planner sizing)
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

    s.det = DeterminismClass::E1;   // DS4 is E1: placement-variant, G2's KL floor measured per class (SPEC:151)
    s.answer_reserve = answer_reserve_cells(g.family);
    return s;
}

// ---- the pack's text geometry (<pack>/ds4.txt; tools/ds4/pack.py's `key value` lines) ----------------------

// One ds4.txt's key-value lines (the engine's Pack::load's parse: the first space splits, a list is
// comma-separated).  False + err when the file is not there.
inline bool parse_ds4_txt(const std::string& dir, std::vector<std::pair<std::string, std::string>>& kv,
                          std::string& err) {
    std::ifstream f(dir + "/ds4.txt");
    if (!f) {
        err = dir + "/ds4.txt: not found (run tools/ds4/pack.py --model <model>)";
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        kv.emplace_back(line.substr(0, sp), line.substr(sp + 1));
    }
    return true;
}

inline std::vector<int> split_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ','))
        if (!x.empty()) out.push_back(std::atoi(x.c_str()));
    return out;
}

inline std::string get_str(const std::vector<std::pair<std::string, std::string>>& kv,
                           const std::string& key, const std::string& def = "") {
    for (const auto& [k, v] : kv)
        if (k == key) return v;
    return def;
}

inline int64_t get_num(const std::vector<std::pair<std::string, std::string>>& kv, const std::string& key,
                       int64_t def = 0) {
    const std::string v = get_str(kv, key);
    return v.empty() ? def : std::atoll(v.c_str());
}

// The geometry from <pack>/ds4.txt's keys (the engine's Geo::from reads the same keys, ds4_model.cu:593).
// The pack's sizing (the experts' and the weights' bytes, the rings') is not in ds4.txt - the tensors
// size them - so those fields stay 0 until unit 2's pack reader fills them; describe() declares the
// shape with them.
inline Geometry geometry_from_ds4_txt(const std::string& dir, std::string& err) {
    Geometry g;
    std::vector<std::pair<std::string, std::string>> kv;
    if (!parse_ds4_txt(dir, kv, err)) return g;
    g.name = dir.empty() ? "" : dir.substr(dir.find_last_of('/') + 1);
    g.vocab = get_num(kv, "vocab_size");
    g.layers = (int) get_num(kv, "num_hidden_layers");
    g.head_dim = (int) get_num(kv, "head_dim");
    g.index_head_dim = (int) get_num(kv, "index_head_dim");
    g.kv_source_layers = split_ints(get_str(kv, "kv_source_layer_ids"));
    g.index_source_layers = split_ints(get_str(kv, "index_source_layer_ids"));
    g.compress_ratios = split_ints(get_str(kv, "compress_ratios"));
    g.n_experts = (int) get_num(kv, "n_routed_experts");
    g.experts_per_token = (int) get_num(kv, "num_experts_per_tok");
    g.dense_layers = (int) get_num(kv, "first_k_dense_replace");
    g.trained_context = get_num(kv, "rope_scaling.original_max_position_embeddings");
    g.has_drafter = get_num(kv, "dspark_block_size") > 0;   // the pack's mtp.* tensors confirm it - unit 2
    g.architecture = get_str(kv, "arch") == "ernie55" ? "ernie55" : "deepseek-v4.1-flash";
    g.vision = !get_str(kv, "vision.hidden_size").empty() || !get_str(kv, "image_token_id").empty();
    return g;
}

// ---- the JSON (ARCH 3's `--describe <pack>` prints the ModelSpec as JSON; unit 2's CLI prints this) --------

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

}  // namespace saguaro::model::ds4