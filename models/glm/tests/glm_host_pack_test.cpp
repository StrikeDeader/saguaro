// models/glm/tests/glm_host_pack_test.cpp - a made-up pack folder (two shards, index.txt, native_experts.txt) read, placed on
// cards and declared for the host's plan. CPU only.
#include "glm/glm_model.hpp"
#include "glm/glm_pack.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace gs = saguaro::model::glm;
using namespace saguaro::model;

static int g_failures = 0, g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

static void put32(std::ostream& o, uint32_t x) { o.write((const char*) &x, 4); }
static void put64(std::ostream& o, uint64_t x) { o.write((const char*) &x, 8); }
static void putstr(std::ostream& o, const std::string& s) {
    put64(o, s.size());
    o.write(s.data(), (std::streamsize) s.size());
}

struct T {
    std::string name;
    uint32_t type;   // 0 F32, 8 Q8_0
    std::vector<uint64_t> dims;
};

static void write_gguf(const std::string& path, const std::map<std::string, uint32_t>& u32s,
                       const std::vector<uint32_t>& head_kv, const std::vector<T>& tensors) {
    std::ofstream f(path, std::ios::binary);
    put32(f, 0x46554747u);
    put32(f, 3);
    put64(f, tensors.size());
    put64(f, u32s.empty() ? 0 : u32s.size() + 2);
    if (!u32s.empty()) {
        putstr(f, "general.architecture");
        put32(f, 8);
        putstr(f, "glm5next");
        for (const auto& [k, v] : u32s) {
            putstr(f, "glm5next." + k);
            put32(f, 4);
            put32(f, v);
        }
        putstr(f, "glm5next.attention.head_count_kv");
        put32(f, 9);
        put32(f, 4);
        put64(f, head_kv.size());
        for (uint32_t v : head_kv) put32(f, v);
    }
    uint64_t off = 0;
    for (const T& t : tensors) {
        putstr(f, t.name);
        put32(f, (uint32_t) t.dims.size());
        uint64_t n = 1;
        for (uint64_t d : t.dims) {
            put64(f, d);
            n *= d;
        }
        put32(f, t.type);
        put64(f, off);
        off += ((t.type == 8 ? n / 32 * 34 : n * 4) + 31) / 32 * 32;
    }
    const uint64_t at = (uint64_t) f.tellp();
    const std::string zeros((size_t) ((32 - at % 32) % 32 + off), '\0');
    f.write(zeros.data(), (std::streamsize) zeros.size());
}

// 6 trunk layers (even ones DSA), 1 dense, a NextN block; 16 experts, 2 a token
static std::string write_pack(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    fs::remove_all(root);
    fs::create_directories(root / "pack");
    const std::map<std::string, uint32_t> m = {
        {"embedding_length", 64}, {"attention.head_count", 4}, {"attention.kv_lora_rank", 32}, {"kda.head_dim", 8},
        {"ssm.conv_kernel", 4}, {"attention.indexer.key_length", 16}, {"attention.indexer.kpool", 4},
        {"attention.indexer.top_k", 8}, {"hyper_connection.count", 4}, {"expert_count", 16}, {"expert_used_count", 2},
        {"expert_feed_forward_length", 32}, {"leading_dense_block_count", 1}, {"vocab_size", 320}, {"block_count", 7},
        {"nextn_predict_layers", 1}, {"context_length", 65536}};
    std::vector<T> a = {{"token_embd.weight", 8, {64, 320}}, {"output.weight", 8, {64, 320}}, {"output_norm.weight", 0, {64}}};
    std::vector<T> b;
    std::string index = "# name served kind\n";
    for (const T& t : a) index += t.name + " s " + (t.type == 8 ? "0" : "1") + "\n";
    for (int il = 0; il < 7; ++il) {
        b.push_back({"blk." + std::to_string(il) + ".attn_q.weight", 8, {64, (uint64_t) (32 * (il + 1))}});
        index += b.back().name + " s 0\n";
    }
    write_gguf((root / "Tiny-GLM-00001-of-00002.gguf").string(), m, {4, 0, 4, 0, 4, 0, 4}, a);
    write_gguf((root / "Tiny-GLM-00002-of-00002.gguf").string(), {}, {}, b);
    std::ofstream(root / "pack" / "index.txt") << index;
    std::ofstream ne(root / "pack" / "native_experts.txt");
    ne << "# layer gu_type d_type gu_off gu_bytes; absolute offsets in Tiny-GLM-00001-of-00002.gguf, 16 experts\n";
    for (int il = 1; il < 6; ++il) ne << il << " 8 8 4096 " << (il < 3 ? 1000 : 2000) << " 0 0\n";
    return (root / "pack").string();
}

int main() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "glm_host_pack_test";
    const std::string dir = write_pack(root);
    unsetenv("SAGUARO_GLM_KV_INT8");

    gs::Pack p;
    std::string err;
    CHECK(gs::read_pack(dir, p, err));
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(p.geometry.name == "Tiny-GLM");
    CHECK(p.geometry.layers == 6 && p.geometry.trained_context == 65536 && p.geometry.dsa_layers() == 3);
    CHECK(p.dense.size() == 6 && p.dense[0] == 2304 && p.dense[5] == 13056);   // 64 x 32(il+1) Q8_0, to 256
    CHECK(p.common == 0 && p.head == 21760 + 256);   // token_embd stays on the host
    CHECK(p.stride.size() == 6 && p.stride[0] == 0 && p.stride[1] == 1088 && p.stride[3] == 2176);   // lcm(16, 34) = 272
    CHECK(p.geometry.expert_bytes == 2000);
    // the model folder and a shard name the same pack
    gs::Pack q;
    CHECK(gs::read_pack(root.string(), q, err) && q.dir == dir);
    CHECK(gs::read_pack((root / "Tiny-GLM-00001-of-00002.gguf").string(), q, err) && q.dir == dir);

    ModelConfig cfg;
    cfg.pack = dir;
    cfg.devices = {0};
    cfg.max_context = 32768;
    {
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->layout == "single");
        CHECK(s.state.size() == 3 && s.state[0].name == "kv" && s.state[1].name == "indexer" && s.state[2].name == "rings");
        CHECK(s.state[0].bytes_per_cell == 3 * 64 && s.state[0].blocks == 3 && s.state[0].tiers == Tier::vram);
        CHECK(s.state[1].bytes_per_cell == 3 * 16 && s.state[1].blocks == 3);
        // the residual pair, 3 KDA layers (32 x 8 + 3 x 32 x 3), 3 DSA layers (2 rings of 16 x 8256), the mark
        CHECK(s.state[2].fixed_bytes == (2 * 4 * 64 + 3 * (256 + 288) + 3 * 2 * 16 * 8256) * 4ull + 64);
        const DevicePlace& d = s.placement->devices[0];
        CHECK(d.cache_slot_bytes == 2176 && d.cache_slots == 5 * 16 && d.cache_min_slots == 5 * (2 + 5));
        CHECK(d.weight_bytes == 2304u + 4352u + 6656u + 8704u + 11008u + 13056u + 21760u + 256u);
        CHECK(s.placement->logits_dev == 0);
        // only what the Model does here
        CHECK(!s.caps.read_beside && !s.caps.images && !s.caps.kv_host_tier && s.caps.drafts.empty() && !s.vision);
    }
    cfg.devices = {2, 0, 1};
    cfg.layout = "2,3";
    {
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.placement && s.placement->devices.size() == 3 && s.placement->layout == "layer-split");
        CHECK(s.state.size() == 3 * 3 && s.state[0].name == "kv.0" && s.state[3].name == "kv.1");
        CHECK(s.state[0].dev == 2 && s.state[3].dev == 0 && s.state[6].dev == 1);
        CHECK(s.state[0].blocks == 1 && s.state[6].blocks == 1);
        CHECK(s.placement->devices[0].cache_slot_bytes == 1088 && s.placement->devices[2].cache_slots == 3 * 16);
        CHECK(s.placement->logits_dev == 1);
    }
    {   // the experts' copy in RAM, booked once (not on the cards' host lines) and shared by the experts each card lacks
        const uint64_t all = 16 * (2 * 1088ull + 3 * 2176ull);
        std::vector<gs::Card> cards;
        CHECK(gs::place(cfg, p, cards).empty() && cards.size() == 3);
        setenv("SAGUARO_GLM_RAM_GB", "100", 1);
        const ModelSpec s = gs::describe_config(cfg);
        uint64_t sum = 0;
        for (const DevicePlace& d : s.placement->devices) sum += d.host_bytes;
        CHECK(s.placement->expert_ram_pinned && !s.placement->expert_ram_whole);
        CHECK(s.placement->expert_ram_bytes == all + 16 * (2 * 1088ull + 2176ull));   // (never more than there is, and where a miss lands)
        {   // free RAM that cannot be read: the careful size, said; not the figure 0
            maya::platform::RamProbePaths nothing;
            nothing.meminfo = "/nonexistent/meminfo";
            unsetenv("SAGUARO_GLM_RAM_GB");
            const ModelSpec u = gs::describe_config_on(cfg, nothing);
            setenv("SAGUARO_GLM_RAM_GB", "100", 1);
            std::vector<gs::Card> want = cards;
            gs::book_prompt_ram(p.geometry, want, maya::platform::kUnknownHostRam);
            CHECK(u.placement->notes.back() == gs::kRamUnknownNote && u.placement->devices[2].host_bytes == want[2].pinned);
            CHECK(want[2].pinned > 96 * 2176 && u.placement->expert_ram_bytes == 0);   // (4 GiB is under the 6 left free)
        }
        gs::share_ram_tier(p, cards, all);
        CHECK(cards[0].ram == 16 * 1088ull && cards[1].ram == 16 * 1088ull && cards[2].ram == 3 * 16 * 2176ull);
        // the prompt path's pinned RAM beside it: chunks of 8192 x 64 floats twice, 2 x 4 more a card hands on, the ring
        const uint64_t rows = 2 * 8192 * 64 * 4ull, hop = 8 * 8192 * 64 * 4ull;
        uint64_t pinned = 0;
        gs::book_prompt_ram(p.geometry, cards, 1ull << 40);
        for (const gs::Card& c : cards) pinned += c.pinned;
        CHECK(cards[0].pinned == rows + hop + 96 * 1088 && cards[2].pinned == rows + 96 * 2176);
        CHECK(sum == pinned);   // (the tier is not on these lines)
        CHECK(s.placement->devices[0].host_bytes == cards[0].pinned);
        gs::book_prompt_ram(p.geometry, cards, 0);
        CHECK(cards[2].pinned == rows + 12 * 2176);   // (little RAM: the smallest ring)
        setenv("SAGUARO_GLM_PREFILL_CHUNK", "2048", 1);
        gs::book_prompt_ram(p.geometry, cards, 0);
        CHECK(cards[2].pinned == rows / 4 + 12 * 2176);
        unsetenv("SAGUARO_GLM_PREFILL_CHUNK");
        // a size that was named is the size of all cards' shares together, not of each
        gs::share_ram_tier(p, cards, 40000);
        CHECK(cards[0].ram + cards[1].ram + cards[2].ram == 40000 && cards[2].ram > cards[0].ram && cards[0].ram > 0);
        gs::share_ram_tier(p, cards, 1000, {16, -1, 48});   // (two cards hold all of theirs)
        CHECK(cards[0].ram == 0 && cards[1].ram == 1000 && cards[2].ram == 0);
        for (gs::Card& c : cards) c.pinned = 0;
        unsetenv("SAGUARO_GLM_RAM_GB");
        uint64_t chat = 0;
        for (const gs::Card& c : cards) chat += c.fixed + 32768ull * (uint64_t) c.dsa * (64 + 16);
        const uint64_t head = 6ull << 30;
        CHECK(gs::ram_tier_bytes(p, cards, 32768, head + chat + 5000) == 5000);
        CHECK(gs::ram_tier_bytes(p, cards, 32768, head) == 0 && gs::ram_tier_bytes(p, cards, 32768, 1ull << 40) == all);
        // several chats: the batched step's activations, and with the grouped experts each further row's miss slots
        const uint64_t one = cards[2].work;
        ModelConfig c2 = cfg;
        c2.parallel = 4;
        CHECK(gs::place(c2, p, cards).empty() && cards[2].work == one + gs::kStepRowsWork);
        setenv("SAGUARO_GLM_GROUP_EXPERTS", "1", 1);
        const uint64_t win = gs::group_window_bytes(p.geometry, 3, 6);
        CHECK(win > 32 * 320 * 4 && win > gs::group_window_bytes(p.geometry, 3, 5));   // (the head's rows)
        CHECK(gs::place(c2, p, cards).empty() && cards[2].work == one + gs::kStepRowsWork + 3 * 8 * 2176 + win);
        unsetenv("SAGUARO_GLM_GROUP_EXPERTS");
    }
    {   // a card's expert pool: what the host sized, else all only where they are known to fit
        std::vector<gs::Card> cards;
        CHECK(gs::place(cfg, p, cards).empty() && cards.size() == 3);
        const gs::Card& c = cards[2];   // 3 layers x 16 experts, floor 3 x (2 + 5)
        ModelConfig k = cfg;
        CHECK(gs::pool_bytes(k, p.geometry, c, 2, nullptr).load == 21 * 2176);   // (the card's memory unknown)
        saguaro::exec::DeviceFact f;
        f.id = c.dev;
        f.vram_bytes = 1ull << 30;
        k.topology.devices = {f};
        CHECK(gs::pool_bytes(k, p.geometry, c, 2, nullptr).load == 21 * 2176);   // (... too small beside the prompt path)
        k.topology.devices[0].vram_bytes = 8ull << 30;
        CHECK(gs::pool_bytes(k, p.geometry, c, 2, nullptr).load == 48 * 2176);
        k.cache_slots = {5, 5, 30};
        CHECK(gs::pool_bytes(k, p.geometry, c, 2, nullptr).load == 30 * 2176);
        saguaro::mem::PlanResult plan;
        plan.valid = true;
        plan.devices.resize(3);
        plan.devices[2].expert_vram = 25 * 2176 + 7;   // what the longest conversations leave
        const gs::PoolBytes b = gs::pool_bytes(k, p.geometry, c, 2, &plan);
        CHECK(b.load == 30 * 2176 && b.full == 25 * 2176);
        k.cache_slots[2] = -1;
        CHECK(gs::pool_bytes(k, p.geometry, c, 2, nullptr).full == 48 * 2176);
    }
    {   // switches the engine reads by their presence are refused at any value, before a load
        CHECK(gs::refused_switch().empty());
        for (const char* n : {"SAGUARO_GLM_SLOW", "SAGUARO_GLM_EXPERT_HELPER", "SAGUARO_GLM_DFLASH"}) {
            setenv(n, "0", 1);
            CHECK(gs::refused_switch().find(n) != std::string::npos);
            unsetenv(n);
        }
        setenv("SAGUARO_GLM_KV_RESIDENT", "0", 1);
        setenv("SAGUARO_GLM_SEQS", "1", 1);
        CHECK(gs::refused_switch().empty());
        setenv("SAGUARO_GLM_KV_RESIDENT", "32768", 1);
        CHECK(!gs::refused_switch().empty());
        unsetenv("SAGUARO_GLM_KV_RESIDENT");
        setenv("SAGUARO_GLM_SEQS", "2", 1);
        CHECK(!gs::refused_switch().empty());
        unsetenv("SAGUARO_GLM_SEQS");
    }
    {   // the engine's own rules
        using maya::core::host_pool_avail;
        using maya::core::host_step_fits;
        CHECK(host_step_fits(32767, 32768, 32768) && !host_step_fits(32768, 32768, 32768));   // (the context's last position)
        CHECK(!host_step_fits(4096, 4096, 32768) && host_step_fits(4095, 4096, 32768));
        const uint64_t M = 1ull << 20, G = 1ull << 30;
        CHECK(host_pool_avail(10 * G, 12 * G, 0, 0, G) == 10 * G);             // the plan's room stands
        CHECK(host_pool_avail(14 * G, 12 * G, 0, 0, G) == 12 * G - 448 * M);   // a pool past the free VRAM leaves the prompt path's
        CHECK(host_pool_avail(10 * G, 12 * G, 300 * M, 0, G) == 10 * G);
        CHECK(host_pool_avail(10 * G, 12 * G, 648 * M, 0, G) == 10 * G - 200 * M);   // seen to take more than was booked
        CHECK(host_pool_avail(G, G, 0, 0, G) == G && host_pool_avail(10 * G, 12 * G, 0, 5 * M, G) == 10 * G - 5 * M);
    }
    cfg.layout = "1,2";   // the middle card has a KDA layer alone: no per-cell parts
    CHECK(gs::describe_config(cfg).state.size() == 2 * 3 + 1);
    {
        cfg.layout.clear();   // shared out by memory: the big card takes more layers
        for (int id : {2, 0, 1}) {
            saguaro::exec::DeviceFact f;
            f.id = id;
            f.vram_bytes = (id == 0 ? 26ull : 10ull) << 30;
            cfg.topology.devices.push_back(f);
        }
        const ModelSpec s = gs::describe_config(cfg);
        const auto& d = s.placement->devices;
        CHECK(d.size() == 3 && d[0].layers.begin == 0 && d[2].layers.end == 6);
        for (const DevicePlace& x : d) CHECK(x.layers.end > x.layers.begin);
    }
    for (const char* bad : {"2", "3,2", "0,3", "2,6", "a,b"}) {
        cfg.layout = bad;
        const ModelSpec s = gs::describe_config(cfg);
        CHECK(s.placement && s.placement->layout == "none" && !s.placement->notes.empty());
    }
    cfg.layout.clear();
    setenv("SAGUARO_GLM_KV_INT8", "1", 1);
    CHECK(gs::read_pack(dir, q, err) && gs::kv_row_bytes(q.geometry) == 34);
    unsetenv("SAGUARO_GLM_KV_INT8");

    // refusals name their reason
    std::ofstream(root / "pack" / "exl3.txt") << "x\n";
    CHECK(!gs::read_pack(dir, q, err) && err.find("EXL3") != std::string::npos);
    std::filesystem::remove(root / "pack" / "exl3.txt");
    std::filesystem::rename(root / "Tiny-GLM-00002-of-00002.gguf", root / "gone");
    CHECK(!gs::read_pack(dir, q, err) && err.find("00002-of-00002") != std::string::npos);
    CHECK(!gs::read_pack((root / "nowhere").string(), q, err) && !err.empty());

    gs::register_glm();
    CHECK(find_family("glm") != nullptr && find_family("glm")->describe == &gs::describe_config);
    std::filesystem::remove_all(root);
    std::printf("glm_host_pack_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
