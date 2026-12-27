// models/ling/tests/ling_spec_test.cpp - the Ling family's declaration over a made-up GGUF (6 blocks, 8 experts, a few
// KB), and its state parts through the conversation store.  No GPU, no engine.
#include "ling/ling_host.hpp"
#include "ling/ling_spec.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace fs = std::filesystem;
namespace sm = saguaro::model;
namespace lg = saguaro::model::ling;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

// ---- a small GGUF ----
struct Gguf {
    std::string kv, dir;
    uint64_t n_kv = 0, n_t = 0, at = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }
    void u32(const std::string& k, uint32_t v) { str(kv, k), put<uint32_t>(kv, 4), put(kv, v), ++n_kv; }
    void f32(const std::string& k, float v) { str(kv, k), put<uint32_t>(kv, 6), put(kv, v), ++n_kv; }
    void boolean(const std::string& k, bool v) { str(kv, k), put<uint32_t>(kv, 7), put<uint8_t>(kv, v), ++n_kv; }
    void s(const std::string& k, const std::string& v) { str(kv, k), put<uint32_t>(kv, 8), str(kv, v), ++n_kv; }
    void arr(const std::string& k, const std::vector<uint32_t>& v) {
        str(kv, k), put<uint32_t>(kv, 9), put<uint32_t>(kv, 4), put<uint64_t>(kv, v.size()), ++n_kv;
        for (uint32_t x : v) put(kv, x);
    }
    void tensor(const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        str(dir, name), put<uint32_t>(dir, (uint32_t) shape.size());
        uint64_t n = 1;
        for (uint64_t d : shape) put(dir, d), n *= d;
        put(dir, type), put(dir, at), ++n_t;
        const uint64_t b = type == 0 ? n * 4 : type == 1 ? n * 2 : n / 32 * 34;   // F32, F16, Q8_0
        at = (at + b + 31) / 32 * 32;
    }
    void write(const fs::path& p) const {
        std::string o;
        put<uint32_t>(o, 0x46554747u), put<uint32_t>(o, 3), put(o, n_t), put(o, n_kv);
        o += kv + dir;
        o.resize((o.size() + 31) / 32 * 32 + at, '\0');
        std::ofstream(p, std::ios::binary) << o;
    }
};

constexpr int L = 6, E = 256, H = 4, DH = 64, KL = 64, R = 32, QN = 32, VH = 64, NE = 8, FF = 512, FE = 128, V = 512, DC = 4;
constexpr bool kKda[L] = {true, true, false, true, true, false};

static Gguf model(const std::string& arch = "bailingmoe3", bool experts = true) {
    Gguf g;
    const std::string a = "bailingmoe3.";
    g.s("general.architecture", arch);
    g.u32(a + "block_count", L), g.u32(a + "embedding_length", E), g.u32(a + "attention.head_count", H);
    g.arr(a + "attention.head_count_kv", {0, 0, H, 0, 0, H});
    g.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f), g.u32(a + "attention.kv_lora_rank", KL);
    g.u32(a + "attention.key_length_mla", QN + R), g.u32(a + "attention.value_length_mla", VH);
    g.u32(a + "rope.dimension_count", R), g.f32(a + "rope.freq_base", 10000.0f), g.u32(a + "attention.key_length", KL + R);
    g.u32(a + "ssm.conv_kernel", DC), g.u32(a + "kda.head_dim", DH), g.f32(a + "kda.gate_lower_bound", -1.0f);
    g.boolean(a + "kda.safe_gate", true);
    g.u32(a + "expert_count", NE), g.u32(a + "expert_used_count", 2), g.u32(a + "expert_gating_func", 2);
    g.u32(a + "feed_forward_length", FF), g.u32(a + "expert_feed_forward_length", FE), g.u32(a + "expert_shared_count", 1);
    g.u32(a + "leading_dense_block_count", 1), g.u32(a + "context_length", 4096);
    const uint64_t DI = H * DH;
    g.tensor("token_embd.weight", {E, V}, 8), g.tensor("output_norm.weight", {E}, 0), g.tensor("output.weight", {E, V}, 1);
    for (int il = 0; il < L; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        g.tensor(b + "attn_norm.weight", {E}, 0), g.tensor(b + "ffn_norm.weight", {E}, 0);
        if (kKda[il]) {
            for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_a.weight", "ssm_g_a.weight"})
                g.tensor(b + n, {E, DI}, 8);
            g.tensor(b + "attn_output.weight", {DI, E}, 8), g.tensor(b + "ssm_beta.weight", {E, H}, 1);
            for (const char* n : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"}) g.tensor(b + n, {DC, 1, DI}, 0);
            g.tensor(b + "ssm_dt.bias", {DI}, 0), g.tensor(b + "ssm_a", {H}, 0), g.tensor(b + "ssm_norm.weight", {DI}, 0);
        } else {
            g.tensor(b + "attn_q.weight", {E, H * (QN + R)}, 8), g.tensor(b + "attn_kv_a_mqa.weight", {E, KL + R}, 8);
            g.tensor(b + "attn_kv_a_norm.weight", {KL}, 0), g.tensor(b + "attn_k_b.weight", {QN, KL, H}, 8);
            g.tensor(b + "attn_v_b.weight", {KL, VH, H}, 8), g.tensor(b + "attn_gate.weight", {E, H}, 1);
            g.tensor(b + "attn_output.weight", {H * VH, E}, 8);
        }
        if (il == 0) {
            g.tensor(b + "ffn_gate.weight", {E, FF}, 8), g.tensor(b + "ffn_up.weight", {E, FF}, 8), g.tensor(b + "ffn_down.weight", {FF, E}, 8);
            continue;
        }
        g.tensor(b + "ffn_gate_inp.weight", {E, NE}, 1), g.tensor(b + "exp_probs_b.bias", {NE}, 0);
        if (experts || il != 3) g.tensor(b + "ffn_gate_exps.weight", {E, FE, NE}, 8);
        g.tensor(b + "ffn_up_exps.weight", {E, FE, NE}, 8), g.tensor(b + "ffn_down_exps.weight", {FE, E, NE}, 8);
        g.tensor(b + "ffn_gate_shexp.weight", {E, FE}, 8), g.tensor(b + "ffn_up_shexp.weight", {E, FE}, 8);
        g.tensor(b + "ffn_down_shexp.weight", {FE, E}, 8);
    }
    return g;
}

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// position p's byte pattern in block il's rows
static uint8_t mark(int il, int64_t p, int k) { return (uint8_t) (il * 37 + p * 11 + k * 3 + 1); }

static void declaration(const std::string& pack) {
    const lg::Facts f = lg::read_facts(pack);
    CHECK(f.vocab == V && f.c.n_layers == L && f.c.ctx_train == 4096);
    const uint64_t expert = lg::align256(lg::align256(lg::align256(E * FE / 32 * 34) + E * FE / 32 * 34) + E * FE / 32 * 34);
    CHECK(f.max_blob == expert && f.layers[0].blob == 0 && f.layers[3].blob == expert && f.layers[3].quant == "Q8_0");
    CHECK(f.head == E * 4 + (uint64_t) E * V / 32 * 34);   // the F16 head stands as Q8_0 rows
    // block 3: norms, five E x DI, output, beta (F16 -> Q8_0), conv, bias / a / norm, the F16 router as F32, its bias, shexp
    const uint64_t DI = H * DH, q = 34;
    CHECK(f.layers[3].dense == 2 * E * 4 + 6 * (E * DI / 32 * q) + E * H / 32 * q + 3 * DC * DI * 4 + (DI + H + DI) * 4 +
                                   E * NE * 4 + NE * 4 + 3 * (E * FE / 32 * q));

    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0};
    sm::ModelSpec s = lg::describe_config(cfg);
    CHECK(s.info.family == "ling" && s.info.vocab == V && s.info.layers == L && s.info.trained_context == 4096);
    CHECK(s.state.size() == 5 && s.experts.size() == 5 && !s.caps.images && s.caps.drafts.empty() && !s.caps.kv_host_tier);
    CHECK(s.state[0].bytes_per_cell == KL * 2 && s.state[0].name == "mla_lat.2" && s.state[1].name == "mla_lat.5");
    CHECK(s.state[2].bytes_per_cell == 2 * R * 2 && s.state[2].blocks == 2);
    CHECK(s.state[3].fixed_bytes == 4 * (lg::align256(H * DH * DH * 4) + lg::align256(3 * DI * (DC - 1) * 4)));
    CHECK(s.state[4].tiers == sm::Tier::host && s.state[4].fixed_bytes == sizeof(lg::StateMeta));
    CHECK(s.placement && s.placement->layout == "single" && s.placement->devices.size() == 1 && s.placement->logits_dev == 0);
    const sm::DevicePlace d = s.placement->devices[0];
    uint64_t dense = f.emb + f.head;
    for (const lg::LayerFacts& l : f.layers) dense += l.dense;
    CHECK(d.weight_bytes == dense && d.work_bytes > 0 && d.cache_slots == 5 * NE && d.cache_slot_bytes == expert);
    CHECK(s.placement->expert_ram_bytes == 5 * NE * expert && s.placement->expert_ram_whole);
    CHECK(d.cache_min_slots == 5 * 4);   // two picks and two more a layer

    cfg.devices = {2, 5};
    s = lg::describe_config(cfg);
    CHECK(s.placement->layout == "layer-split" && s.placement->devices.size() == 2 && s.placement->logits_dev == 5);
    CHECK(s.placement->devices[0].layers.begin == 0 && s.placement->devices[0].layers.end == 3 && s.placement->devices[1].layers.end == L);
    CHECK(s.placement->devices[0].weight_bytes + s.placement->devices[1].weight_bytes == dense);
    CHECK(s.state.size() == 7 && s.state[0].dev == 2 && s.state[3].dev == 5 && s.state[3].blocks == 1);

    // the engine's buffers: the BLAS workspace, the prompt kernels' rows, a recorded step a chat, the pinned RAM
    CHECK(d.work_bytes > (32ull << 20) + 6 * 4 * E * 4 && d.scratch_bytes > (72ull << 20));
    const uint64_t P = 1024, stages = 2 * lg::kPrefillBatch * expert;
    CHECK(d.host_bytes >= stages + P * 2 * 8 + 2 * 4 * E * 4 + 8 * NE * 4);
    CHECK(s.placement->devices[0].host_bytes == d.host_bytes + P * E * 4);
    CHECK(lg::pinned_bytes(f, 1, 2048) == lg::pinned_bytes(f, 1, 1024) + 1024 * 2 * 8);   // (the picks and weights of a chunk's rows)
    {
        sm::ModelConfig four = cfg;
        four.parallel = 4;
        CHECK(lg::describe_config(four).placement->devices[0].scratch_bytes > s.placement->devices[0].scratch_bytes);
    }

    // INT8 rows; a context past the trained one adds the rope levels, on the host
    sm::ModelConfig k = cfg;
    k.devices = {0}, k.kv = "q8", k.max_context = 16384;
    s = lg::describe_config(k);
    CHECK(s.state.size() == 6 && s.state[0].bytes_per_cell == KL + KL / 32 * 2 && s.state[2].bytes_per_cell == 2 * R * 2);
    CHECK(s.state[4].name == "rope.16384" && s.state[4].tiers == sm::Tier::host && s.state[4].bytes_per_cell == 1);
    CHECK(s.caps.kv_formats.size() == 2 && s.caps.kv_formats[0] == "f16");

    // a card whose blocks are all KDA has no K/V parts
    cfg.devices = {0, 1, 2, 3, 4};
    s = lg::describe_config(cfg);
    CHECK(s.state.size() == 8);
    for (const sm::StatePart& p : s.state) CHECK((p.bytes_per_cell > 0) != (p.fixed_bytes > 0));

    // refusals, by name
    const auto refused = [&](sm::ModelConfig c, const char* why) {
        const sm::ModelSpec r = lg::describe_config(c);
        return r.placement && r.placement->devices.empty() && !r.placement->notes.empty() && has(r.placement->notes[0], why);
    };
    cfg.devices = {0};
    sm::ModelConfig c = cfg;
    c.max_context = (1 << 20) + 1;
    CHECK(refused(c, "past the longest"));
    c = cfg, c.kv = "q4";
    CHECK(refused(c, "K/V format"));
    c = cfg, c.devices = {0, 1, 0};
    CHECK(refused(c, "card 0 is named twice"));
    c = cfg, c.tp = 2;
    CHECK(refused(c, "tensor parallel"));
    c = cfg, c.layout = "exec";
    CHECK(refused(c, "layout"));
    c = cfg, c.pack = pack + ".none";
    CHECK(lg::describe_config(c).info.vocab == 0);

    // the chunk follows what the card has left beside its dense weights
    sm::ModelConfig t = cfg;
    lg::Shape sh;
    t.topology.devices.push_back({});
    t.topology.devices[0].id = 0, t.topology.devices[0].vram_bytes = 4ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 256);
    t.topology.devices[0].vram_bytes = 24ull << 30;
    CHECK(lg::make_shape(f, t, &sh).empty() && sh.chunk == 2048);

    lg::register_ling();
    CHECK(sm::find_family("ling") != nullptr);
}

// The rows the engine would write, through the store: growth moves every run, a file brings them back.
static void store_round(const std::string& pack, const fs::path& dir, bool q8, int64_t ctx) {
    sm::ModelConfig cfg;
    cfg.pack = pack, cfg.devices = {0, 1}, cfg.max_context = ctx, cfg.kv = q8 ? "q8" : "";
    const int row = q8 ? KL + KL / 32 * 2 : KL * 2;
    const lg::Facts f = lg::read_facts(pack);
    const sm::ModelSpec spec = lg::describe(f, cfg);
    lg::Shape sh;
    lg::PartIndex ix;
    CHECK(lg::make_shape(f, cfg, &sh).empty());
    lg::state_parts(f.c, sh.split, sh.devices, sh.q8, sh.ctx, &ix);
    const auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = ctx, sc.dir = dir.string();
    sc.identity = saguaro::conv::spec_identity(spec, pack);
    const auto touch = [&](saguaro::conv::Record& r, int64_t from, int64_t to, bool write) {
        std::vector<lg::LayerState> ls;
        const std::string why = lg::layer_states(f.c, sh.split, ix, sm::KvView{r.views}, to, &ls);
        CHECK(why.empty());
        if (!why.empty()) return false;
        bool same = true;
        const auto at = [&](uint8_t* p, uint8_t v) { write ? (void) (*p = v) : (void) (same &= *p == v); };
        for (int il = 0; il < L; ++il) {
            const lg::LayerState& l = ls[(size_t) il];
            if (kKda[il]) {
                for (size_t k = 0; k < lg::kda_state_bytes(f.c); ++k) at(l.state + k, mark(il, 0, (int) k));
                for (size_t k = 0; k < lg::kda_conv_bytes(f.c); ++k) at(l.conv + k, mark(il, 5, (int) k));
                continue;
            }
            for (int64_t p = from; p < to; ++p) {
                for (int k = 0; k < row; ++k) at(l.lat + p * row + k, mark(il, p, k));
                for (int k = 0; k < R * 2; ++k) at(l.k_pe + p * R * 2 + k, mark(il, p, k + 7));
            }
        }
        auto& m = *(lg::StateMeta*) r.views[(size_t) ix.meta].host.base;
        write ? (void) (m.len = to) : (void) (same &= m.len == to);
        return same;
    };
    std::string err;
    {
        saguaro::conv::Store st(spec, *mem, sc);
        saguaro::conv::Record* r = st.create(0, err);
        CHECK(r != nullptr);
        if (!r) return;
        CHECK(st.ensure_cells(*r, 16, err));
        CHECK(touch(*r, 0, 16, true));
        r->fed.assign(16, 7);
        std::vector<lg::LayerState> ls;
        CHECK(!lg::layer_states(f.c, sh.split, ix, sm::KvView{r->views}, r->cells + 1, &ls).empty());   // past the region
        CHECK(st.ensure_cells(*r, 100, err) && r->cells >= 100);
        CHECK(touch(*r, 0, 16, false));
        CHECK(touch(*r, 16, 100, true));
        r->fed.assign(100, 7);
        // the rows turned after a checkpoint: the rollback takes meta back, the rows keep their level
        const sm::KvView kv{r->views};
        const std::vector<int32_t> prompt(100, 7);
        CHECK(st.checkpoint(*r, prompt, err));
        lg::set_row_level(ix, kv, 0, 100, lg::kYarn);
        ((lg::StateMeta*) r->views[(size_t) ix.meta].host.base)->len = -1;
        CHECK(st.restore_checkpoint(*r, err));
        CHECK(lg::row_level(ix, kv, 100) == (ctx > 4096 ? lg::kYarn : lg::kPlain) && lg::row_level(ix, kv, 0) == lg::kPlain);
        CHECK(st.park(*r, err) && st.make_resident(*r, err));
        CHECK(touch(*r, 0, 100, false));
        CHECK(st.save(*r, err));
    }
    saguaro::conv::Store st(spec, *mem, sc);
    CHECK(st.load_dir() == 1);
    const auto recs = st.records();
    CHECK(recs.size() == 1 && st.make_resident(*recs[0], err) && recs[0]->fed.size() == 100);
    if (recs.size() == 1) {
        CHECK(touch(*recs[0], 0, 100, false));
        CHECK(lg::row_level(ix, sm::KvView{recs[0]->views}, 100) == (ctx > 4096 ? lg::kYarn : lg::kPlain));
    }
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("ling_spec_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir / "saves");
    const std::string pack = (dir / "tiny-ling.gguf").string();
    model().write(pack);
    declaration(pack);
    store_round(pack, dir / "saves", false, 4096);
    fs::create_directories(dir / "saves-1");
    store_round(pack, dir / "saves-1", true, 16384);
    const auto throws = [&](const Gguf& g, const char* why) {
        g.write(dir / "bad.gguf");
        try {
            lg::read_facts((dir / "bad.gguf").string());
        } catch (const std::exception& e) {
            return has(e.what(), why);
        }
        return false;
    };
    CHECK(throws(model("llama"), "not a bailingmoe3"));
    CHECK(throws(model("bailingmoe3", false), "no routed experts in block 3"));
    if (std::getenv("LING_KEEP")) std::printf("%s\n", pack.c_str());
    else fs::remove_all(dir);
    std::printf("ling_spec_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
