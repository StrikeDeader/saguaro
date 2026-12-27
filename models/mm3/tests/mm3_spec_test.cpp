// models/mm3/tests/mm3_spec_test.cpp - the MiniMax-M3.1 declaration over a made-up small GGUF-style pack (6 layers, 8
// experts, 2 KB of names and a sparse file): geometry, state parts, placement, refusals, and the parts' runs as the
// engine's per-layer caches.  No GPU, no engine.
#include "mm3/mm3_runtime.hpp"
#include "mm3/mm3_spec.hpp"

#include "mm3_take.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

namespace sm = saguaro::model;
namespace fam = saguaro::model::mm3;

static int g_checks = 0, g_failures = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

constexpr int kLayers = 6, kDense = 1, kExperts = 8, kDim = 256, kFf = 256, kVocab = 300;
constexpr int64_t kTrained = 65536;

// the pack: mm3.txt, tensors.txt, one file of zeros that holds every tensor
static std::string write_pack(const std::filesystem::path& dir, bool short_file = false, int topk = 16) {
    std::filesystem::create_directories(dir);
    std::ofstream m(dir / "mm3.txt"), t(dir / "tensors.txt");
    std::string moe, sparse;
    for (int i = 0; i < kLayers; ++i) {
        moe += std::string(i ? "," : "") + (i < kDense ? "0" : "1");
        sparse += i ? ",1" : "1";
    }
    m << "hidden_size " << kDim << "\nnum_hidden_layers " << kLayers << "\nnum_attention_heads 64\nnum_key_value_heads 4\n"
      << "head_dim 128\nrotary_dim 64\nvocab_size " << kVocab << "\nnum_local_experts " << kExperts
      << "\nnum_experts_per_tok 4\nintermediate_size " << kFf << "\ndense_intermediate_size 512\nshared_intermediate_size 256\n"
      << "rope_theta 10000000.0\nrms_norm_eps 1e-06\nrouted_scaling_factor 2.0\nswiglu_alpha 1.702\nswiglu_limit 7.0\n"
      << "max_position_embeddings " << kTrained << "\nmoe_layer_freq " << moe
      << "\nsparse_attention_config.sparse_attention_freq " << sparse
      << "\nsparse_attention_config.sparse_num_index_heads 4\nsparse_attention_config.sparse_index_dim 128\n"
      << "sparse_attention_config.sparse_topk_blocks " << topk << "\nsparse_attention_config.sparse_block_size 128\n"
      << "sparse_attention_config.sparse_local_block 1\nbos_token_id 1\neos_token_id 2\nformat gguf\nquant_name tiny-mm3\n"
      << "model_dir " << dir.string() << "\n";
    uint64_t off = 0;
    t << "file 0 weights.bin\n";
    auto add = [&](const std::string& n, const char* ty, uint64_t bytes, int a, int b) {
        t << "t " << n << " " << ty << " 0 " << off << " " << bytes << " " << a;
        if (b) t << " " << b;
        t << "\n";
        off += bytes;
    };
    const uint64_t q8 = kDim / 32 * 34;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", "F32", kDim * 4, kDim, 0);
        add(p + "self_attn.q_proj.weight", "Q8_0", 8192 * q8, 8192, kDim);
        add(p + "self_attn.index_q_proj.weight", "Q8_0", 512 * q8, 512, kDim);
        if (l < kDense) {
            add(p + "mlp.gate_proj.weight", "Q8_0", 512 * q8, 512, kDim);
            continue;
        }
        for (int e = 0; e < kExperts; ++e)
            for (const char* r : {"w1", "w3", "w2"})   // (the last layer's experts larger: the slot is the largest's)
                add(p + "block_sparse_moe.experts." + std::to_string(e) + "." + r + ".weight", "IQ2_XXS",
                    l == kLayers - 1 ? 20000 : 17000, kFf, kDim);
    }
    add("language_model.lm_head.weight", "Q8_0", (uint64_t) kVocab * q8, kVocab, kDim);
    std::ofstream(dir / "weights.bin").put(0);
    std::filesystem::resize_file(dir / "weights.bin", short_file ? off - 1 : off);
    return dir.string();
}

static sm::ModelConfig config(const std::string& pack, std::vector<int> devs) {
    sm::ModelConfig c;
    c.pack = pack;
    c.devices = std::move(devs);
    c.max_context = 8192;
    c.parallel = 2;
    for (int d : c.devices) {
        saguaro::exec::DeviceFact f;
        f.id = d;
        f.vram_bytes = 16ull << 30;
        f.numa_node = d / 2;
        c.topology.devices.push_back(f);
    }
    return c;
}

static void test_declaration(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0}));
    CHECK(s.info.family == "mm3" && s.info.name == "tiny-mm3" && s.info.layers == kLayers && s.info.vocab == kVocab);
    CHECK(s.info.trained_context == kTrained && s.answer_reserve == 32768);
    CHECK(s.caps.kv_host_tier && !s.caps.images && s.caps.drafts.empty() && !s.vision);
    CHECK(s.state.size() == 5);
    uint64_t cell = 0;
    for (const sm::StatePart& p : s.state) {
        CHECK(p.blocks == kLayers && p.bytes_per_cell % p.blocks == 0 && p.fixed_bytes == 0 && p.dev == 0);
        cell += p.bytes_per_cell;
        CHECK(p.tiers == (p.name == "index.0" ? sm::Tier::vram : sm::Tier::both));
    }
    // (today's cache: K and V int8 with an F32 scale a row of 128, 4 KV heads, and a 128-value BF16 index key)
    CHECK(cell == (uint64_t) kLayers * (2 * 4 * (128 + 4) + 256));
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == -1);
    const sm::DevicePlace& d = s.placement->devices[0];
    CHECK(d.cache_slot_bytes == 3 * ::mm3::up(20000));
    CHECK(d.cache_slots == (kLayers - kDense) * kExperts && d.cache_min_slots == kLayers - kDense);
    CHECK(s.experts.size() == (size_t) (kLayers - kDense) && s.experts[0].bytes_per_expert == 3 * ::mm3::up(17000));
    const uint64_t q8 = kDim / 32 * 34;
    CHECK(d.weight_bytes == kLayers * (kDim * 4 + (8192 + 512) * q8) + 512 * q8 + kVocab * q8 + kDim * 4);
}

static void test_placement(const std::string& pack) {
    const sm::ModelSpec one = fam::describe_family(config(pack, {0}));
    const sm::ModelSpec s = fam::describe_family(config(pack, {2, 3}));
    CHECK(s.placement && s.placement->devices.size() == 2 && s.state.size() == 10);
    if (!s.placement || s.placement->devices.size() != 2) return;
    const auto& d = s.placement->devices;
    CHECK(d[0].dev == 2 && d[1].dev == 3 && d[0].numa == 1);
    CHECK(d[0].layers.begin == 0 && d[0].layers.end == d[1].layers.begin && d[1].layers.end == kLayers);
    CHECK(d[0].weight_bytes + d[1].weight_bytes == one.placement->devices[0].weight_bytes);
    CHECK(d[0].cache_slots + d[1].cache_slots == one.placement->devices[0].cache_slots);
    uint64_t a = 0, b = 0;
    for (const auto& p : one.state) a += p.bytes_per_cell;
    std::set<std::string> names;
    for (size_t i = 0; i < s.state.size(); ++i) {
        b += s.state[i].bytes_per_cell;
        names.insert(s.state[i].name);
        CHECK(s.state[i].dev == (i < 5 ? 2 : 3));
    }
    CHECK(a == b && names.size() == 10);
    // a longer context: larger block-score buffers, the same weights
    sm::ModelConfig c = config(pack, {2, 3});
    c.max_context = 65536;
    const sm::ModelSpec l = fam::describe_family(c);
    CHECK(l.placement->devices[0].work_bytes > d[0].work_bytes);
    // past 32K also the gather slots: all 512 blocks of 1,056 bytes a position, and none without the wide read
    CHECK(d[0].read_bytes == 0 && l.placement->devices[0].read_bytes == 512ull * 128 * 1056 + 513 * 4 + 6 * fam::kPage);
    c.wide_read = false;
    const sm::ModelSpec w = fam::describe_family(c);
    CHECK(w.placement->devices[0].read_bytes == 0);
    CHECK(w.placement->devices[0].work_bytes + l.placement->devices[0].read_bytes == l.placement->devices[0].work_bytes);
}

static void test_refusals(const std::string& pack, const std::string& broken) {
    auto why = [](const sm::ModelConfig& c) {
        const sm::ModelSpec s = fam::describe_family(c);
        return s.placement && s.placement->devices.empty() && !s.placement->notes.empty() ? s.placement->notes.front() : std::string();
    };
    sm::ModelConfig c = config(pack, {0});
    CHECK(why(c).empty());
    c.parallel = 9;
    CHECK(why(c).find("at most 8 conversations") != std::string::npos);
    c = config(pack, {0});
    c.draft = 3;
    CHECK(why(c).find("drafts are not on the model host yet (--draft 3)") != std::string::npos);
    c.draft = 0;
    c.lookup = true;
    CHECK(why(c).find("prompt lookup") != std::string::npos);
    c.lookup = false;
    c.draft = -1;   // (the drafter's own most: this family has none)
    CHECK(why(c).empty());
    c = config(pack, {0});
    c.tp = 2;
    CHECK(why(c).find("tensor parallel") != std::string::npos);
    c = config(pack, {0});
    c.layout = "tp-stages";
    CHECK(why(c).find("no layout") != std::string::npos);
    c = config(pack, {0});
    c.topology.devices[0].cc_major = 6;
    CHECK(why(c).find("7.0") != std::string::npos);
    CHECK(why(config(pack, {0, 1, 2, 3, 4, 5, 6, 7})).find("name fewer cards") != std::string::npos);
    CHECK(why(config(broken, {0})).find("outside its file") != std::string::npos);
    CHECK(why(config(pack + "-none", {0})).find("mm3.txt") != std::string::npos);
}

static void test_caches(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0, 1}));
    constexpr int64_t kCells = 512;
    std::vector<std::vector<uint8_t>> mem;
    std::vector<sm::PartView> parts;
    for (const sm::StatePart& p : s.state) {
        mem.emplace_back((size_t) (p.bytes_per_cell * kCells));
        sm::PartView v;
        v.vram = {mem.back().data(), mem.back().size(), kCells, p.dev};
        parts.push_back(v);
    }
    std::vector<::mm3::HostKv> kv;
    std::string err;
    CHECK(fam::layer_caches(s, sm::KvView{parts}, 0, kCells, kv, err) && kv.size() == (size_t) kLayers);
    // every layer's runs are filled whole with a mark of their own: no byte is missed and none is shared
    int mark = 0;
    const size_t rows = (size_t) kCells * 4;
    for (const ::mm3::HostKv& h : kv) {
        uint8_t* at[5] = {h.kc, h.ks, h.vc, h.vs, (uint8_t*) h.ic};
        const size_t n[5] = {rows * 128, rows * 4, rows * 128, rows * 4, (size_t) kCells * 256};
        for (int i = 0; i < 5; ++i) {
            CHECK(at[i] != nullptr);
            if (at[i] == nullptr) return;
            ++mark;
            bool clean = true;
            for (size_t b = 0; b < n[i]; ++b) clean &= at[i][b] == 0, at[i][b] = (uint8_t) mark;
            CHECK(clean);
        }
    }
    bool full = true;
    for (const auto& m : mem)
        for (uint8_t b : m) full &= b != 0;
    CHECK(full);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, kCells + 1, kv, err) && err.find("does not hold") != std::string::npos);
    parts[3].split = 128;   // (one part slid, the others not)
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, kCells, kv, err));
    parts.pop_back();
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 0, 1, kv, err) && err.find("state parts") != std::string::npos);
}

// A window: positions [0, 300) in the host regions, [300, 428) on the card.  Every row the engine would read (the host
// pointer below the split, the card's from it on) is the row the runtime put there.
static void test_window(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0, 1}));
    constexpr int64_t kSplit = 300, kWin = 128, kHostCells = 512, kAll = kSplit + kWin;
    std::vector<std::vector<uint8_t>> mem;
    mem.reserve(2 * s.state.size());
    std::vector<sm::PartView> parts;
    auto mark = [](size_t part, int block, int64_t pos) { return (uint8_t) (1 + (part * 37 + (size_t) block * 11 + (size_t) pos * 3) % 251); };
    for (size_t i = 0; i < s.state.size(); ++i) {
        const sm::StatePart& p = s.state[i];
        const bool both = p.tiers == sm::Tier::both;
        const int64_t first = both ? kSplit : 0, cells = both ? kWin : kAll;
        const size_t row = p.bytes_per_cell / (size_t) p.blocks;
        sm::PartView v;
        auto fill = [&](int64_t cap, int64_t from, int64_t n) {
            mem.emplace_back((size_t) cap * p.bytes_per_cell);
            for (int b = 0; b < p.blocks; ++b)
                for (int64_t c = 0; c < n; ++c)
                    std::fill_n(mem.back().begin() + (ptrdiff_t) (((size_t) b * (size_t) cap + (size_t) c) * row), row, mark(i, b, from + c));
            return mem.back().data();
        };
        v.vram = {fill(cells, first, cells), (uint64_t) cells * p.bytes_per_cell, cells, p.dev};
        if (both) v.host = {fill(kHostCells, 0, kSplit), (uint64_t) kHostCells * p.bytes_per_cell, kHostCells, -1};
        v.split = first;
        parts.push_back(v);
    }
    std::vector<::mm3::HostKv> kv;
    std::string err;
    CHECK(fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll, kv, err));
    bool right = kv.size() == (size_t) kLayers;
    for (size_t i = 0; right && i < s.state.size(); ++i) {
        const sm::StatePart& p = s.state[i];
        const size_t row = p.bytes_per_cell / (size_t) p.blocks;
        for (int b = 0; b < p.blocks; ++b) {
            const ::mm3::HostKv& h = kv[(size_t) (p.layers.begin + b)];
            const uint8_t* card[5] = {h.kc, h.ks, h.vc, h.vs, (const uint8_t*) h.ic};
            const uint8_t* old[5] = {h.hkc, h.hks, h.hvc, h.hvs, nullptr};
            for (int64_t c = 0; c < kAll; ++c) {
                const bool host = c < h.split && old[i % 5] != nullptr;
                const uint8_t* at = (const uint8_t*) ((uintptr_t) (host ? old[i % 5] : card[i % 5]) + (size_t) c * row);
                right = right && h.split == kSplit && at[0] == mark(i, b, c) && at[row - 1] == mark(i, b, c);
            }
        }
    }
    CHECK(right);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit - 1, kAll, kv, err) && err.find("below the K/V window") != std::string::npos);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll + 1, kv, err));
    parts[0].host.cells = kSplit - 1;
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kSplit, kAll, kv, err));
}

// A chat in the runtime's own store with a window of 256 of 2,048 positions: read in chunks, decoded, rewound, parked and
// brought back.  Each call writes its positions through the engine's pointers; every earlier one must still be there.
static void test_store(const std::string& pack) {
    sm::ModelConfig cfg = config(pack, {0, 1});
    cfg.max_context = 2048;
    const sm::ModelSpec s = fam::describe_family(cfg);
    const auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 64;
    sc.max_cells = 2048;
    sc.window_cells = 256;
    sc.host_step_cells = 128;
    for (const sm::StatePart& p : s.state) sc.part_dev.push_back(p.dev);
    saguaro::conv::Store store(s, *mem, sc);
    std::string err;
    saguaro::conv::Record* rec = store.create(0, err);
    CHECK(rec != nullptr);
    if (!rec) return;
    std::vector<::mm3::HostKv> kv;
    static constexpr size_t kRow[5] = {512, 16, 512, 16, 256};
    auto cell = [&](int li, int part, int64_t c) {
        const ::mm3::HostKv& h = kv[(size_t) li];
        const uint8_t* card[5] = {h.kc, h.ks, h.vc, h.vs, (const uint8_t*) h.ic};
        const uint8_t* old[5] = {h.hkc, h.hks, h.hvc, h.hvs, nullptr};
        return (uint8_t*) ((uintptr_t) (part < 4 && c < h.split ? old[part] : card[part]) + (size_t) c * kRow[part]);
    };
    auto val = [](int li, int part, int64_t c, int turn) { return (uint8_t) ((li * 41 + part * 17 + (int) c * 7 + turn * 101) & 255); };
    std::vector<int> turn_of(2048, 0);
    auto holds = [&](int64_t n) {
        bool ok = true;
        for (int li = 0; ok && li < kLayers; ++li)
            for (int part = 0; ok && part < 5; ++part)
                for (int64_t c = 0; ok && c < n; ++c) {
                    const uint8_t* at = cell(li, part, c);
                    const uint8_t w = val(li, part, c, turn_of[(size_t) c]);
                    ok = at[0] == w && at[kRow[part] / 2] == w && at[kRow[part] - 1] == w;
                }
        return ok;
    };
    auto call = [&](int64_t pos, int64_t n, int turn) {
        if (!store.unslide(*rec, pos, err) || !store.ensure_cells(*rec, pos + n, err)) return false;
        if (!fam::layer_caches(s, store.kv(*rec), pos, pos + n, kv, err) || !holds(pos)) return false;
        for (int64_t c = pos; c < pos + n; ++c) {
            turn_of[(size_t) c] = turn;
            for (int li = 0; li < kLayers; ++li)
                for (int part = 0; part < 5; ++part) std::fill_n(cell(li, part, c), kRow[part], val(li, part, c, turn));
        }
        rec->fed.assign((size_t) (pos + n), 7);
        return holds(pos + n);
    };
    bool ok = true;
    int64_t pos = 0;
    for (; ok && pos < 1000; pos += 100) ok = call(pos, 100, 1);
    for (; ok && pos < 1300; ++pos) ok = call(pos, 1, 1);
    if (!ok) std::fprintf(stderr, "at %lld: %s\n", (long long) pos, err.c_str());
    CHECK(ok && kv[0].split > 1000 && store.stats().grows > 0);
    ok = call(500, 100, 2) && call(600, 1, 2);   // (an edited message: back below the window)
    CHECK(ok && kv[0].split < 500 && store.stats().unslides == 1);
    for (pos = 601; ok && pos < 1601; pos += 100) ok = call(pos, 100, 3);
    CHECK(ok);
    CHECK(store.park(*rec, err) && store.make_resident(*rec, err) && call(1601, 50, 4));
}

// The experts' pool leaves the parked conversations their state, at most a quarter of the host's room.
static void test_pool() {
    CHECK(fam::pool_bytes(100, 1000, 0, 50) == 100);    // (the experts are fewer than the room)
    CHECK(fam::pool_bytes(1000, 1000, 0, 50) == 950);
    CHECK(fam::pool_bytes(1000, 1000, 0, 900) == 750);
    CHECK(fam::pool_bytes(600, 1000, 400, 500) == 500);   // (windowed: its host tier, and room to park the rest)
    CHECK(fam::pool_bytes(100, 1000, 900, 2000) == 0);
}

// The experts a card gives up: layer 0's are 3 MB, layer 1's 5 MB, regions in 2 MB granules, 4 held each, one stays.
static void test_take() {
    constexpr size_t MB = 1u << 20;
    auto up2 = [](int, size_t b) { return (b + 2 * MB - 1) / (2 * MB) * (2 * MB); };
    const std::map<int, ::mm3::TakeLayer> held = {{0, {3 * MB, 12 * MB, 4, 1}}, {1, {5 * MB, 20 * MB, 4, 1}}};
    std::vector<::mm3::ColdExpert> c;
    for (int e = 0; e < 4; ++e) c.push_back({(uint32_t) (10 + e), 0, e}), c.push_back({(uint32_t) (20 + e), 1, e});
    // more than may leave (3 x 5 MB + 3 x 3 MB, less the granules): all that may, not nothing
    const ::mm3::Take all = ::mm3::pick_cold(c, held, 40 * MB, true, up2);
    CHECK(all.go && all.freed == 8 * MB + 14 * MB && all.pick.at(0).size() == 3 && all.pick.at(1).size() == 3);
    CHECK(!::mm3::pick_cold(c, held, 40 * MB, false, up2).go);   // (saguaro-mm3: all of it or none)
    // enough: the coldest alone
    const ::mm3::Take some = ::mm3::pick_cold(c, held, 6 * MB, true, up2);
    CHECK(some.freed == 6 * MB && some.pick.at(0) == (std::vector<int>{0, 1}) && some.pick.count(1) == 0);
    // an expert whose leaving frees no granule stays
    const std::map<int, ::mm3::TakeLayer> small = {{0, {MB / 2, 2 * MB, 4, 1}}};
    const ::mm3::Take none = ::mm3::pick_cold({{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}, small, MB, true, up2);
    CHECK(!none.go && none.freed == 0 && none.pick.at(0).empty());
    // (saguaro-mm3 trims nothing)
    CHECK(::mm3::pick_cold({{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}, small, MB, false, up2).pick.at(0).size() == 3);
}

// A bad layer behind good ones is found before any layer is written (Model::set_host_kv asks this first).
static void test_host_kv_fault() {
    uint8_t b[4];
    uint16_t ic[1];
    std::vector<::mm3::HostKv> v(3, ::mm3::HostKv{b, b, b, b, ic});
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).empty());
    v[2].ks = nullptr;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false) == "layer 2 has no memory for its caches");
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), true, false).empty());   // (BF16 K has no scales)
    v[2].ks = b;
    v[1].split = 7;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).find("layer 1 has no host rows below position 7") == 0);
    v[1].hkc = v[1].hks = v[1].hvc = v[1].hvs = b;
    CHECK(::mm3::host_kv_fault(v.data(), v.size(), false, false).empty());
    CHECK(!::mm3::host_kv_fault(v.data(), v.size(), false, true).empty());   // (no BF16 window)
}

// Without a window the gather slots' room holds experts; the attention's parts are booked at the knob's splits.
static void test_booking(const std::string& pack) {
    CHECK(fam::load_slots(100, 500, 10, 95, false) == 109 && fam::load_slots(100, 500, 10, 95, true) == 100);
    CHECK(fam::load_slots(495, 500, 10, 95, false) == 500 && fam::load_slots(-1, 500, 10, 95, false) == -1);
    auto work = [&] { return fam::describe_family(config(pack, {0})).placement->devices[0].work_bytes; };
    const uint64_t base = work();
    setenv("SAGUARO_MM3_ATTN_SPLIT", "8", 1);
    CHECK(base - work() == 8ull * 16 * 4 * 16 * 130 * 4);
    setenv("SAGUARO_MM3_ATTN_SPLIT", "64", 1);
    CHECK(work() == base);   // (at most the 16 blocks this pack keeps)
    const std::string wide = write_pack(std::filesystem::path(pack).parent_path() / "wide", false, 64);
    auto wide_work = [&] { return fam::describe_family(config(wide, {0})).placement->devices[0].work_bytes; };
    const uint64_t w64 = wide_work();
    unsetenv("SAGUARO_MM3_ATTN_SPLIT");
    CHECK(w64 - wide_work() == 48ull * 16 * 4 * 16 * 130 * 4);
}

static void test_registry(const std::string& pack) {
    fam::register_mm3();
    const sm::Family* f = sm::find_family("mm3");
    CHECK(f != nullptr);
    if (!f) return;
    const auto m = f->factory(config(pack, {0}));
    CHECK(m != nullptr);
    sm::ReadCtx ctx;
    const int32_t tok = 1;
    const sm::Status st = m->prefill(sm::SeqView{}, std::span<const int32_t>(&tok, 1), ctx);
    CHECK(!st.ok && st.message.rfind("mm3: ", 0) == 0);   // (unbound, or a build without the engine: by name)
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("mm3_spec_test." + std::to_string(std::filesystem::hash_value(std::filesystem::current_path())));
    std::filesystem::remove_all(dir);
    const std::string pack = write_pack(dir / "pack"), broken = write_pack(dir / "short", true);
    test_declaration(pack);
    test_placement(pack);
    test_refusals(pack, broken);
    test_caches(pack);
    test_window(pack);
    test_store(pack);
    test_pool();
    test_take();
    test_host_kv_fault();
    test_booking(pack);
    test_registry(pack);
    std::filesystem::remove_all(dir);
    std::printf("mm3_spec_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
