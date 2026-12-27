// models/hy4/tests/hy4_spec_test.cpp - the Hy4 family without a card: a small made-up model as a packed folder and as a
// GGUF header (the same declaration from both), the parts' sizes and layout, the placement, the refusals, and the parts
// through the host's Store (growth, checkpoint, save and load).
#include "hy4/hy4_family.hpp"
#include "hy4/hy4_run.hpp"
#include "hy4/hy4_spec.hpp"
#include "hy4_model.hpp"   // (Options and external_refusal: no GPU header in it)

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace hf = saguaro::model::hy4fam;
namespace fs = std::filesystem;

static int checks = 0, failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        ++checks;                                                           \
        if (!(c)) {                                                         \
            ++failures;                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                   \
    } while (0)

struct T {
    const char* name;
    uint32_t type;
    const char* tn;
    std::vector<uint64_t> ne;
    uint64_t bytes;
};
// layer 0 dense and indexed, 1 and 2 sliding window, 3 indexed; 8 experts of Q8_0
static std::vector<T> tensors() {
    std::vector<T> t = {{"token_embd.weight", 0, "F32", {256, 1000}, 1024000},
                        {"output.weight", 0, "F32", {256, 1000}, 1024000},
                        {"output_norm.weight", 0, "F32", {256}, 1024},
                        {"blk.0.attn_q_a.weight", 30, "BF16", {256, 64}, 32768},
                        {"blk.0.ffn_up.weight", 0, "F32", {256, 512}, 524288}};
    static const std::string names[3][3] = {
        {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"},
        {"blk.2.ffn_gate_exps.weight", "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"},
        {"blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"}};
    for (const auto& l : names)
        for (const std::string& n : l) t.push_back({n.c_str(), 8, "Q8_0", {256, 256, 8}, 256 / 32 * 34 * 256 * 8});
    return t;
}

static void write_folder(const fs::path& d, const std::string& arch, int kpool) {
    fs::create_directories(d);
    std::ofstream(d / "hy4.txt")
        << "arch " << arch << "\nn_layer 4\nn_mtp 0\nn_embd 256\nn_vocab 1000\ncontext_length 65536\nn_ff 512\n"
        << "n_dense_lead 1\nn_expert 8\nn_expert_used 2\nn_ff_exp 256\nn_expert_latent 256\nswiglu_limit 0.0,0.0,0.0,0.0\n"
        << "rms_eps 1e-05\nq_lora 64\nkv_lora 512\nk_mla 128\nv_mla 64\nrope_dim 64\nrope_base 10000.0\n"
        << "rope_base_swa 10000.0\nn_swa 512\nheads 64,64,64,64\nswa 0,1,1,0\nindexer 1,0,0,1\nix_heads 4\nix_dim 128\n"
        << "ix_top_k 64\nix_kpool " << kpool << "\nix_select_tail 1\nhc 2\nhc_eps 1e-06\nhc_magnitude 1.0\nbos 1\neos 2\n"
        << "model_dir /nowhere/Hy4-Tiny\n";
    std::ofstream t(d / "tensors.txt");
    t << "file 0 tiny.gguf\n";
    uint64_t off = 0;
    for (const T& x : tensors()) {
        t << "t " << x.name << " " << x.tn << " 0 " << off << " " << x.bytes;
        for (uint64_t n : x.ne) t << " " << n;
        t << "\n";
        off += x.bytes;
    }
}

// a GGUF of the same model: the header, and a data section of zeros (sparse)
static void write_gguf(const fs::path& p, const std::string& arch) {
    std::string b;
    auto raw = [&](const void* v, size_t n) { b.append((const char*) v, n); };
    auto u32 = [&](uint32_t v) { raw(&v, 4); };
    auto u64 = [&](uint64_t v) { raw(&v, 8); };
    auto str = [&](const std::string& s) { u64(s.size()), b += s; };
    uint64_t n_kv = 0;
    std::string head;
    auto kU = [&](const std::string& k, uint32_t v) { str("hy_v4_flash." + k), u32(4), u32(v), ++n_kv; };
    auto kF = [&](const std::string& k, float v) { str("hy_v4_flash." + k), u32(6), raw(&v, 4), ++n_kv; };
    auto kA = [&](const std::string& k, std::vector<uint32_t> v) {
        str("hy_v4_flash." + k), u32(9), u32(4), u64(v.size());
        for (uint32_t x : v) u32(x);
        ++n_kv;
    };
    str("general.architecture"), u32(8), str(arch), ++n_kv;
    kU("block_count", 4), kU("embedding_length", 256), kU("vocab_size", 1000), kU("context_length", 65536);
    kU("feed_forward_length", 512), kU("leading_dense_block_count", 1), kU("expert_count", 8), kU("expert_used_count", 2);
    kU("expert_feed_forward_length", 256), kU("expert_latent_length", 256), kF("attention.layer_norm_rms_epsilon", 1e-5f);
    kU("attention.q_lora_rank", 64), kU("attention.kv_lora_rank", 512), kU("attention.key_length_mla", 128);
    kU("attention.value_length_mla", 64), kU("rope.dimension_count", 64), kF("rope.freq_base", 10000);
    kF("rope.freq_base_swa", 10000), kU("attention.sliding_window", 512), kU("attention.head_count", 64);
    kA("attention.sliding_window_pattern", {0, 1, 1, 0}), kA("attention.indexer.types", {1, 0, 0, 1});
    kU("attention.indexer.head_count", 4), kU("attention.indexer.key_length", 128), kU("attention.indexer.top_k", 64);
    kU("attention.indexer.kpool", 16), kU("attention.indexer.kpool_select_tail", 1), kU("hyper_connection.count", 2);
    kF("hyper_connection.epsilon", 1e-6f), kF("hyper_connection.magnitude", 1);
    uint64_t off = 0;
    const std::vector<T> ts = tensors();
    for (const T& x : ts) {
        str(x.name), u32((uint32_t) x.ne.size());
        for (uint64_t n : x.ne) u64(n);
        u32(x.type), u64(off);
        off = (off + x.bytes + 31) / 32 * 32;
    }
    std::string h = "GGUF";
    const uint32_t ver = 3;
    const uint64_t nt = ts.size();
    h.append((const char*) &ver, 4).append((const char*) &nt, 8).append((const char*) &n_kv, 8);
    {
        std::ofstream f(p, std::ios::binary);
        f << h << b;
    }
    fs::resize_file(p, (h.size() + b.size() + 31) / 32 * 32 + off);
}

static bool same(const sm::ModelSpec& a, const sm::ModelSpec& b) {
    if (a.state.size() != b.state.size() || a.must.size() != b.must.size() || a.experts.size() != b.experts.size()) return false;
    for (size_t i = 0; i < a.state.size(); ++i)
        if (a.state[i].bytes_per_cell != b.state[i].bytes_per_cell || a.state[i].fixed_bytes != b.state[i].fixed_bytes ||
            a.state[i].blocks != b.state[i].blocks)
            return false;
    for (size_t i = 0; i < a.must.size(); ++i)
        if (a.must[i].bytes != b.must[i].bytes) return false;
    return a.info.vocab == b.info.vocab && a.info.trained_context == b.info.trained_context &&
           a.placement->devices[0].cache_slot_bytes == b.placement->devices[0].cache_slot_bytes &&
           a.placement->devices[0].work_bytes == b.placement->devices[0].work_bytes;
}

// engram.bin's sizes alone: all the declaration reads of it
static void write_engram(const fs::path& d, int ngram, int modules = 2, int heads = 2, int dim = 64) {
    const int32_t h[7] = {1000, modules, ngram, heads, dim, 0, 4096};
    std::ofstream(d / "engram.bin", std::ios::binary).write("HYE1", 4).write((const char*) h, sizeof h);
}

// an engine that reads the tail as bind_state does and says what the Engram's n-grams would see
struct FakeEngine {
    bool forward_ok = true, settle_ok = true;
    int binds = 0;
    std::vector<int32_t> seen;   // the 7 tokens before the position of the last forward
    int64_t pos = 0;
    const int32_t* tail = nullptr;
    bool bind_state(const ::hy4::StateView& v, int64_t p, std::string&) { return ++binds, tail = v.tail, pos = p, true; }
    bool forward(const int*, int, int64_t, int, float*, std::string& e) {
        seen.clear();
        for (int64_t p = std::max<int64_t>(0, pos - 7); p < pos; ++p) seen.push_back(tail[p % 8]);
        if (!forward_ok) e = "forward";
        return forward_ok;
    }
    bool settle(std::string& e) {
        if (!settle_ok) e = "settle";
        return settle_ok;
    }
};

static bool refuses(const sm::ModelConfig& cfg, const char* word) {
    hf::Hy4Family m(cfg);
    const sm::Status s = m.bind({});
    if (s.ok || s.message.find(word) == std::string::npos) std::fprintf(stderr, "  bind said: %s\n", s.message.c_str());
    return !s.ok && s.message.find(word) != std::string::npos;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("hy4_spec_test_" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    write_folder(dir / "pack", "hy_v4_flash", 16);
    write_gguf(dir / "tiny.gguf", "hy_v4_flash");
    write_gguf(dir / "other.gguf", "llama");
    write_folder(dir / "odd", "hy_v4_flash", 1);

    sm::ModelConfig cfg;
    cfg.pack = (dir / "pack").string();
    cfg.max_context = 4096;
    cfg.devices = {0};
    const sm::ModelSpec s = hf::describe_config(cfg);

    // ---- the declaration, by numbers worked out by hand
    CHECK(s.info.family == "hy4" && s.info.name == "Hy4-Tiny" && s.info.vocab == 1000 && s.info.layers == 4);
    CHECK(s.info.trained_context == 65536 && s.answer_reserve == 32768 && s.rewind == 0);
    CHECK(!s.caps.images && s.caps.drafts.empty() && !s.vision);
    CHECK(s.state.size() == 4);
    if (s.state.size() != 4) return 1;
    CHECK(s.state[0].bytes_per_cell == 2 * (512 + 64) * 2 && s.state[0].blocks == 2 && s.state[0].dev == 0);
    CHECK(s.state[1].bytes_per_cell == 2 * 128 * 4 / 16 && s.state[1].blocks == 2);
    const uint64_t ring = 512 + 1024;
    CHECK(s.state[2].fixed_bytes == 2 * ring * 1152 + 2 * ring * 2 * 128 * 4 && s.state[2].bytes_per_cell == 0);
    CHECK(s.state[3].fixed_bytes == 32 && s.state[3].tiers == sm::Tier::host && s.state[3].dev == -1);
    CHECK(s.must.size() == 5 && s.must[0].bytes == 2 * 32768 + 256 + 524288 + 256 && s.must[1].bytes == 0);
    CHECK(s.must[4].bytes == 1024000 + 1024 + 512);
    CHECK(s.experts.size() == 3 && s.experts[0].n == 8 && s.experts[0].quant == "Q8_0");
    CHECK(s.experts[0].bytes_per_expert == 3 * 557056 / 8 + 768);
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == -1);
    CHECK(s.placement->devices[0].cache_slots == 24 && s.placement->devices[0].cache_slot_bytes == 3 * 557056 / 8 + 768);
    CHECK(s.placement->devices[0].work_bytes > (160ull << 20));
    CHECK(s.placement->expert_ram_bytes == 0);   // (Q8_0 experts: no 4-bit copies)
    {   // the copies of IQ2_XXS experts: nine quarters of them, at most a quarter of the RAM
        hf::Weights w;
        w.experts.push_back({{1, 3}, 8, 1000, "IQ2_XXS", 0});
        CHECK(hf::copies_bytes(w, 1ull << 40) == 18000 && hf::copies_bytes(w, 4000) == 1000);
        w.experts.push_back({{3, 4}, 8, 1000, "Q8_0", 0});
        CHECK(hf::copies_bytes(w, 1ull << 40) == 0);
    }

    // ---- the GGUF's header says the same; a small context has small rings
    sm::ModelConfig gc = cfg;
    gc.pack = (dir / "tiny.gguf").string();
    CHECK(same(s, hf::describe_config(gc)));
    sm::ModelConfig shorter = cfg;
    shorter.max_context = 1000;   // (rounded up to whole groups: 1008)
    CHECK(hf::describe_config(shorter).state[2].fixed_bytes == 2 * ((1008 * 1152 + 255) / 256 * 256) + 2 * 1008 * 1024);

    // ---- the plan's figures
    {   // the card's buffers: the engine's sum (a number of its old in-class one), the first request's, 128 staging slots
        hf::Geometry geo;
        std::string err;
        CHECK(hf::read_geometry(cfg.pack, geo, err));
        ::hy4::ScratchIn in;
        in.max_ctx = 4096;
        const size_t base = ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in);
        CHECK(base == 762549504u);
        const uint64_t slot = 3 * 557056 / 8 + 768, first = (72ull << 20) + (1024 * 24 * 17 + 17 * 1024 + 256) * 4 + 65536;
        CHECK(s.placement->devices[0].work_bytes == base + first + 128 * slot);
        // HY4_ATTN_SUB: fewer attention rows, and the decoded matrices' cache (80 Mi F16 values) beside them
        in.A = 256;
        const size_t sub = ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in);
        CHECK(sub == 601914880u);
        ::setenv("SAGUARO_HY4_ATTN_SUB", "256", 1);
        CHECK(hf::describe_config(cfg).placement->devices[0].work_bytes == sub + first + 128 * slot);
        ::unsetenv("SAGUARO_HY4_ATTN_SUB");
        in.A = 1024, in.dense_max = 16384;
        ::setenv("SAGUARO_HY4_DENSE_MAX", "16384", 1);
        CHECK(hf::describe_config(cfg).placement->devices[0].work_bytes ==
              ::hy4::scratch_bytes(geo.pack.g, geo.pack.eg, in) + first + 128 * slot);
        ::unsetenv("SAGUARO_HY4_DENSE_MAX");
        // the pinned host memory: h_x, h_eg (one byte), h_valid + h_pos, h_ids + h_w, h_lat + h_cpu, the bounce, the maps
        CHECK(s.placement->devices[0].host_bytes == 1024 * (4 * 2 * 256 + 1 + 16 + 128 + 2 * 4 * 256) + 128 * slot + 64);
    }

    // ---- what is not there yet, by name
    sm::ModelConfig two = cfg;
    two.devices = {0, 1};
    const sm::ModelSpec s2 = hf::describe_config(two);
    CHECK(s2.placement && s2.placement->devices.empty() && s2.placement->notes.front().find("several cards") != std::string::npos);
    sm::ModelConfig tp = cfg;
    tp.layout = "tp-stages";
    CHECK(hf::describe_config(tp).placement->devices.empty());
    for (const char* bad : {"other.gguf", "odd", "missing"}) {
        sm::ModelConfig b = cfg;
        b.pack = (dir / bad).string();
        CHECK(hf::describe_config(b).state.empty() && !hf::describe_config(b).placement);
        CHECK(refuses(b, "hy4: "));
    }
    ::unsetenv("SAGUARO_HY4_HOST");
    CHECK(refuses(cfg, "SAGUARO_HY4_HOST"));
    ::setenv("SAGUARO_HY4_HOST", "1", 1);
    CHECK(refuses(gc, "packed folder"));
    CHECK(refuses(two, "one card"));
    sm::ModelConfig dr = cfg;
    dr.draft = 2;
    CHECK(refuses(dr, "drafter"));
    // (switches of the environment: before the load, and only where they change something)
    ::setenv("SAGUARO_HY4_RING_SLACK", "2048", 1);
    CHECK(refuses(cfg, "SAGUARO_HY4_RING_SLACK=2048"));
    ::setenv("SAGUARO_HY4_RING_SLACK", "512", 1);   // (under a chunk: the same rings)
    CHECK(refuses(cfg, "no GPU engine"));
    ::unsetenv("SAGUARO_HY4_RING_SLACK");
    ::setenv("SAGUARO_HY4_PSTREAM", "1", 1);
    CHECK(refuses(cfg, "SAGUARO_HY4_PSTREAM"));
    ::unsetenv("SAGUARO_HY4_PSTREAM");
    // (the Engram's sizes: declared up to 8 tokens an n-gram, refused past it - the engine's load is not needed to say so)
    write_folder(dir / "eg", "hy_v4_flash", 16);
    sm::ModelConfig eg = cfg;
    eg.pack = (dir / "eg").string();
    for (int n : {8, 12, 1}) {
        write_engram(dir / "eg", n);
        CHECK(hf::describe_config(eg).state.empty() == (n != 8));
        CHECK(refuses(eg, n == 8 ? "no GPU engine" : "n-grams of"));
    }
    write_engram(dir / "eg", 3, 2, 2, 40);   // (rows of no whole 32)
    CHECK(refuses(eg, "Engram geometry"));
    write_engram(dir / "eg", 3);             // (h_eg: 2 layers x 4 columns x 64 bytes a token, not 1)
    CHECK(hf::describe_config(eg).placement->devices[0].host_bytes == s.placement->devices[0].host_bytes + 1024 * 511);
    sm::ModelConfig vi = cfg;
    vi.mmproj = "x.gguf";
    CHECK(refuses(vi, "pictures"));
    CHECK(refuses(cfg, "no GPU engine"));   // (this program is built without the engine)
    {
        hf::Hy4Family m(cfg);
        const int32_t tok = 1;
        sm::ReadCtx rc;
        CHECK(!m.prefill(sm::SeqView{}, {&tok, 1}, rc).ok);
        CHECK(m.read_chunk() == 1024);
    }

    // ---- the engine's guard: the adapter's options pass, each other one does not
    {
        ::hy4::Options ok;
        ok.gpus = {0}, ok.tp = 0, ok.kv = 0, ok.kv_streaming = 0, ok.kv_spill = 0, ok.vision = false;
        CHECK(::hy4::external_refusal(ok) == nullptr);
        auto no = [&](auto set) {
            ::hy4::Options o = ok;
            set(o);
            return ::hy4::external_refusal(o) != nullptr;
        };
        using O = ::hy4::Options;
        CHECK(no([](O& o) { o.gpus = {0, 1}; }) && no([](O& o) { o.gpus.clear(); }) && no([](O& o) { o.tp = -1; }));
        CHECK(no([](O& o) { o.tp = 2; }) && no([](O& o) { o.layer_split = {4}; }) && no([](O& o) { o.kv = -1; }));
        CHECK(no([](O& o) { o.kv_streaming = -1; }) && no([](O& o) { o.kv_resident = 4096; }) && no([](O& o) { o.kv_spill = -1; }));
        CHECK(no([](O& o) { o.mtp = true; }) && no([](O& o) { o.dfly2 = true; }) && no([](O& o) { o.vision = true; }));
        CHECK(no([](O& o) { o.snap_every = 4096; }));
    }

    // ---- one call: memory shorter than it says is refused before the engine, and a failed call changes no history
    {
        const ::hy4::StateShape sh = [&] {
            hf::Geometry geo;
            std::string err;
            CHECK(hf::read_geometry(cfg.pack, geo, err));
            return hf::state_shape(geo.pack.g, cfg.max_context);
        }();
        const int64_t cells = 64;
        std::vector<uint8_t> lat(2 * 64 * sh.latent_cell()), pool(2 * 64 * sh.pool_cell()), rings(sh.rings_bytes());
        std::vector<int32_t> tail(8, -1), ids(20);
        for (int i = 0; i < 20; ++i) ids[(size_t) i] = 100 + i;
        std::vector<sm::PartView> parts((size_t) hf::kParts);
        parts[hf::kLatent].vram = {lat.data(), lat.size(), cells};
        parts[hf::kPool].vram = {pool.data(), pool.size(), cells};
        parts[hf::kRings].vram = {rings.data(), rings.size(), 0};
        parts[hf::kTail].host = {tail.data(), 32, 0};
        sm::SeqView row;
        row.kv.parts = parts;
        FakeEngine en;
        auto run = [&](int64_t pos, size_t n) {
            row.pos = pos;
            return hf::run_row(en, sh, row, std::span<const int32_t>(ids).subspan((size_t) pos, n), nullptr);
        };
        for (int part : {hf::kLatent, hf::kPool, hf::kRings}) {
            --parts[(size_t) part].vram.bytes;
            CHECK(!run(0, 1).ok && en.binds == 0);
            ++parts[(size_t) part].vram.bytes;
        }
        CHECK(run(0, 10).ok && en.binds == 1);
        const std::vector<int32_t> before = tail, hist = {103, 104, 105, 106, 107, 108, 109};
        for (int bad = 0; bad < 2; ++bad) {   // (the forward fails; the forward passes and the card's wait fails)
            en.forward_ok = bad != 0, en.settle_ok = bad != 1;
            const sm::Status st = run(10, 6);
            CHECK(!st.ok && st.message.find(bad ? "settle" : "forward") != std::string::npos && tail == before);
        }
        en.forward_ok = en.settle_ok = true;
        CHECK(run(10, 6).ok && en.seen == hist);   // (the same call again: the true tokens before it)
        CHECK(run(16, 1).ok && en.seen == std::vector<int32_t>({109, 110, 111, 112, 113, 114, 115}));
        // (a step whose second row failed: the first one's token stands in a slot no n-gram at its position reads)
        CHECK(run(16, 1).ok && en.seen == std::vector<int32_t>({109, 110, 111, 112, 113, 114, 115}));
    }

    // ---- the parts in the Store: a row written at one size is found at the next, by the engine's own addressing
    {
        ::hy4::StateShape sh;
        hf::Geometry geo;
        std::string err;
        CHECK(hf::read_geometry(cfg.pack, geo, err));
        sh = hf::state_shape(geo.pack.g, cfg.max_context);
        CHECK(sh.rings_bytes() == s.state[2].fixed_bytes && sh.ring_at(1) == ring * 1024 && sh.indexed() == 2);
        auto mem = saguaro::mem::make_host_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 40;   // (no multiple of the 16 positions a group has)
        sc.max_cells = 4096;
        sc.dir = (dir / "sessions").string();
        sc.identity = saguaro::conv::spec_identity(s, cfg.pack);
        fs::create_directories(sc.dir);
        saguaro::conv::Store st(s, *mem, sc);
        saguaro::conv::Record* r = st.create(0, err);
        CHECK(r != nullptr);
        if (!r) return 1;
        const size_t lc = sh.latent_cell(), pr = (size_t) sh.ix_dim * sh.pool_b;
        auto lat = [&](saguaro::conv::Record& q, int run, int64_t p) {
            return (uint8_t*) q.views[0].vram.base + ((size_t) run * (size_t) q.views[0].vram.cells + (size_t) p) * lc;
        };
        auto pool = [&](saguaro::conv::Record& q, int run, int64_t grp) {
            return (uint8_t*) q.views[1].vram.base + (size_t) run * (size_t) q.views[1].vram.cells * sh.pool_cell() + (size_t) grp * pr;
        };
        auto pat = [](int run, int64_t p, int kind) { return (uint8_t) (run * 91 + p * 7 + kind * 31 + 1); };
        auto write = [&](saguaro::conv::Record& q, int64_t a, int64_t b) {
            for (int run = 0; run < 2; ++run) {
                for (int64_t p = a; p < b; ++p) std::memset(lat(q, run, p), pat(run, p, 0), lc);
                for (int64_t g = a / 16; g < b / 16; ++g) std::memset(pool(q, run, g), pat(run, g, 1), pr);
            }
        };
        auto good = [&](saguaro::conv::Record& q, int64_t n) {
            for (int run = 0; run < 2; ++run) {
                for (int64_t p = 0; p < n; ++p)
                    if (lat(q, run, p)[0] != pat(run, p, 0) || lat(q, run, p)[lc - 1] != pat(run, p, 0)) return false;
                for (int64_t g = 0; g < n / 16; ++g)
                    if (pool(q, run, g)[0] != pat(run, g, 1) || pool(q, run, g)[pr - 1] != pat(run, g, 1)) return false;
            }
            return true;
        };
        CHECK(st.ensure_cells(*r, 37, err));
        write(*r, 0, 37);
        r->fed.assign(37, 5);
        CHECK(good(*r, 37));
        CHECK(st.ensure_cells(*r, 300, err) && r->views[0].vram.cells == r->views[1].vram.cells);
        CHECK(good(*r, 37));
        write(*r, 37, 300);
        r->fed.assign(300, 5);
        CHECK(good(*r, 300));
        // the fixed parts: the rings and the tail, back at the checkpoint
        CHECK(r->views[2].vram.base && r->views[3].host.base && r->views[3].host.bytes >= 32);
        std::memset(r->views[2].vram.base, 3, sh.rings_bytes());
        std::memset(r->views[3].host.base, 4, 32);
        CHECK(st.checkpoint(*r, std::vector<int32_t>(300, 5), err));
        std::memset(r->views[2].vram.base, 9, sh.rings_bytes());
        std::memset(r->views[3].host.base, 9, 32);
        CHECK(st.restore_checkpoint(*r, err));
        auto fixed = [&](saguaro::conv::Record& q) {
            const uint8_t *a = (const uint8_t*) q.views[2].vram.base, *b = (const uint8_t*) q.views[3].host.base;
            return a[0] == 3 && a[sh.rings_bytes() - 1] == 3 && b[0] == 4 && b[31] == 4;
        };
        CHECK(fixed(*r) && good(*r, 300));
        CHECK(st.park(*r, err) && st.make_resident(*r, err) && good(*r, 300) && fixed(*r));
        CHECK(st.save(*r, err));
        saguaro::conv::Store st2(s, *mem, sc);
        CHECK(st2.load_dir() == 1);
        for (saguaro::conv::Record* q : st2.records()) CHECK(st2.make_resident(*q, err) && good(*q, 300) && fixed(*q));
        CHECK(::hy4::state_ring(1000, 512, 1024, 1024) == 1000 && ::hy4::state_ring(4096, 512, 0, 1024) == 1536);
    }

    fs::remove_all(dir);
    std::printf("hy4_spec_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
