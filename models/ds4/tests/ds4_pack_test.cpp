// models/ds4/tests/ds4_pack_test.cpp - the pack's sizes and the model host's declaration (ds4_pack.hpp) on a made-up
// pack written here, and that state through the host's Store: grown, parked, saved, loaded by a second store, every
// byte back. No card, no engine, no model file. `--write DIR` only writes the pack (saguaro-model-fake --plan's test).
#include "ds4/ds4_model_host.hpp"
#include "ds4/ds4_pack.hpp"
#include "ds4/ds4_room.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
namespace sm = saguaro::model;
namespace ds4 = saguaro::model::ds4;

static int checks = 0, failures = 0;
#define CHECK(c) (++checks, (c) ? (void) 0 : (void) (++failures, std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c)))

struct Shape {
    const char* arch = "";
    const char* ratios = "0,2,2,1,1,0";   // six layers and none past them
    int skip_expert = -1;                 // layer 2's expert left out
    bool engram = true;
};

static void write_pack(const std::string& dir, const Shape& sh = {}) {
    fs::create_directories(dir);
    std::ofstream g(dir + "/ds4.txt");
    if (sh.arch[0]) g << "arch " << sh.arch << "\n";
    g << "vocab_size 1000\nhidden_size 1024\nnum_hidden_layers 6\nhead_dim 512\nindex_head_dim 128\nsliding_window 128\n"
         "n_routed_experts 4\nnum_experts_per_tok 2\ncompress_ratios " << sh.ratios << "\nkv_source_layer_ids 1,3\n"
         "index_source_layer_ids 2\nrope_scaling.original_max_position_embeddings 65536\nrope_scaling.factor 16\n"
         "dspark_block_size 5\nengram_layer_ids 1\n";
    std::ofstream t(dir + "/tensors.txt");
    unsigned long long off = 0;
    auto put = [&](const std::string& n, unsigned long long bytes) {
        t << "t " << n << " Q8_0 0 " << off << " " << bytes << " 1 " << bytes << "\n";
        off += bytes;
    };
    t << "file 0 made-up.gguf\n";
    put("embed.weight", 5000);
    put("layers.1.engram.embed.weight", 7000);
    put("head.weight", 9000);
    put("vision.patch.weight", 11000);
    for (int il = 0; il < 6; ++il) {
        put("layers." + std::to_string(il) + ".attn.wq_a.weight", 1u << 20);
        for (int e = 0; e < 4; ++e) {
            if (il == 2 && e == sh.skip_expert) continue;
            for (int w = 1; w <= 3; ++w)
                put("layers." + std::to_string(il) + ".ffn.experts." + std::to_string(e) + ".w" + std::to_string(w) + ".weight",
                    (1u << 20) + (il == 5 ? 4096u : 0u));
        }
    }
    put("mtp.0.attn.wq_a.weight", 3000);
    put("mtp.0.ffn.experts.0.w1.weight", 500);
    if (sh.engram) {
        std::ofstream b(dir + "/engram.bin", std::ios::binary);
        const int32_t hdr[6] = {1000, 1, 4, 1, 8, 0};
        b.write("DSE1", 4);
        b.write((const char*) hdr, sizeof hdr);
    }
}

static const sm::StatePart* part(const sm::ModelSpec& s, const std::string& n) {
    for (const sm::StatePart& p : s.state)
        if (p.name == n) return &p;
    return nullptr;
}

static void refuses(const std::string& dir, const Shape& sh, const char* word, std::vector<int> devs = {0}) {
    fs::remove_all(dir);
    write_pack(dir, sh);
    sm::ModelConfig cfg;
    cfg.pack = dir, cfg.devices = std::move(devs);
    const sm::ModelSpec s = ds4::describe_host(cfg);
    const bool named = s.placement && s.placement->devices.empty() && s.placement->notes.size() == 1 &&
                       s.placement->notes[0].find(word) != std::string::npos;
    if (!named) std::fprintf(stderr, "  said: %s\n", s.placement && !s.placement->notes.empty() ? s.placement->notes[0].c_str() : "(nothing)");
    CHECK(named);
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--write") == 0) {
        write_pack(argv[2]);
        return 0;
    }
    const std::string root = (fs::temp_directory_path() / ("ds4_pack_test_" + std::to_string((long) ::getpid()))).string();
    const std::string dir = root + "/Made-Up/maya-ds4";
    write_pack(dir);

    // ---- the sizes
    ds4::Pack p;
    std::string err;
    CHECK(ds4::read_pack(dir, p, err));
    CHECK(err.empty());
    CHECK(p.g.name == "Made-Up");
    CHECK(p.g.trained_context == 1048576);
    CHECK(p.dense_bytes == 6ull * (1u << 20) + 9000);
    CHECK(p.host_bytes == 12000);
    CHECK(p.experts == 24);
    CHECK(p.expert_bytes == 72ull * (1u << 20) + 12ull * 4096);
    CHECK(p.expert_max == 3ull * ((1u << 20) + 4096));
    CHECK(p.mtp_bytes == 3500 && p.mtp_blocks == 1);
    CHECK(p.engram_ngram == 4);

    // ---- the layout: only the KV source an indexer layer reads keeps index keys
    ds4::StateLayout l;
    CHECK(ds4::state_layout(p, l, err));
    CHECK(l.sources.size() == 2);
    CHECK(l.sources[0].layer == 1 && l.sources[0].ratio == 2 && l.sources[0].ik);
    CHECK(l.sources[1].layer == 3 && l.sources[1].ratio == 1 && !l.sources[1].ik);
    CHECK(l.win_bytes == 128u * 528u);
    CHECK(l.ckv_row == 288 && l.ik_row == 80 && l.tail == 3);
    CHECK(l.comp_bytes[1] == 4096 && l.comp_bytes[3] == 0 && l.comp_bytes[0] == 0);
    CHECK(l.rings_bytes == 6u * 67584u + 2u * 4096u);
    for (size_t i = 0; i < l.win_at.size(); ++i) CHECK(l.win_at[i] % 256 == 0);
    CHECK(l.kv_at[1] == l.win_at[1] + 67584 && l.score_at[1] == l.kv_at[1] + 4096 && l.win_at[2] == l.score_at[1] + 4096);
    // rows [0, floor(pos / ratio)) lie within pos cells, whatever the ratio
    for (int r = 1; r <= 7; ++r)
        for (int64_t pos = 0; pos < 200; ++pos) CHECK((uint64_t) (pos / r) * 288 <= (uint64_t) pos * ds4::cell_bytes(288, r));

    // ---- the declaration
    sm::ModelConfig cfg;
    cfg.pack = dir, cfg.devices = {0}, cfg.parallel = 2;
    const sm::ModelSpec s = ds4::describe_host(cfg);
    CHECK(s.info.family == "ds4" && s.info.vocab == 1000 && s.info.layers == 6);
    CHECK(s.state.size() == 5);
    CHECK(part(s, "rings") && part(s, "rings")->fixed_bytes == l.rings_bytes);
    CHECK(part(s, "kv.1") && part(s, "kv.1")->bytes_per_cell == 144);
    CHECK(part(s, "kv.3") && part(s, "kv.3")->bytes_per_cell == 288);
    CHECK(part(s, "index_keys.1") && part(s, "index_keys.1")->bytes_per_cell == 40);
    CHECK(part(s, "index_keys.3") == nullptr);
    CHECK(part(s, "engram_tail") && part(s, "engram_tail")->tiers == sm::Tier::host && part(s, "engram_tail")->fixed_bytes == 12);
    CHECK(s.caps.drafts.empty() && !s.caps.images && !s.caps.read_beside && s.caps.parallel.empty());
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == 0);
    CHECK(s.placement->devices[0].cache_slots == 24 && s.placement->devices[0].cache_slot_bytes == p.expert_max);
    CHECK(s.placement->devices[0].weight_bytes == p.dense_bytes);

    // ---- the engine's own buffers: V4.1-Flash's numbers, each sum's known terms and what they grow with
    {
        maya::ds4::WorkGeo g;
        g.vocab = 129280, g.dim = 5120, g.hc = 4, g.heads = 64, g.hd = 512, g.q_lora = 1280, g.o_lora = 1024, g.o_groups = 8;
        g.ff = 2304, g.win = 128, g.ix_heads = 32, g.ix_hd = 128, g.ix_topk = 512, g.cand_topk = 2048, g.cand_blk = 8;
        g.cand_src = true, g.eg_layers = 2, g.eg_cols = 24, g.eg_hd = 256, g.ctx = 1048576;
        const size_t w1m = maya::ds4::window_work_bytes(g), c1m = maya::ds4::chunk_work_bytes(g, 24ull << 30, 0);
        const size_t c8k = maya::ds4::chunk_work_bytes(g, 24ull << 30, 8192);
        CHECK(w1m > 16ull * 1048640 * 4 && w1m < 256ull << 20);          // (the indexer's scores, a row a context long)
        CHECK(c1m > 32ull * 1048640 * 4 && c1m < 1024ull << 20);
        CHECK(c8k - c1m > 8192ull * 4 * 5120 * 4);                       // (the streams' rows)
        CHECK(maya::ds4::chunk_work_bytes(g, 0, 0) < c1m);               // (a small card: the small slabs)
        g.ctx = 131072;
        CHECK(maya::ds4::window_work_bytes(g) < w1m);
        CHECK(maya::ds4::ring_work_bytes(11u << 20) == 36ull * (11u << 20) && maya::ds4::ring_work_bytes(0) == 0);
        CHECK(maya::ds4::ring_work_bytes(300u << 20) == 4ull * (300u << 20));
        const ds4::Work w = ds4::work_of(p, l, 1048576, 0);
        CHECK(s.placement->devices[0].work_bytes == w.card() && s.placement->devices[0].host_bytes == w.pinned + w.engram);
        // (at the experts' own sizes, not the largest one's)
        CHECK(s.placement->expert_ram_bytes == p.expert_bytes + 2ull * (uint64_t) p.g.layers * p.expert_max + (1ull << 30) &&
              p.expert_bytes <= (uint64_t) p.experts * p.expert_max && !s.placement->expert_ram_whole);

        // a GGUF's prompt rows: in the expert slots where the card's room holds them twice, else the engine's own, booked
        ds4::Pack q = p;
        q.format = "gguf", q.work = g, q.dense_bytes = 5440ull << 20, q.expert_max = 11u << 20;
        const uint64_t rows8k = maya::ds4::chunk_work_bytes(g, 24ull << 30, 8192) - maya::ds4::chunk_work_bytes(g, 24ull << 30, 0);
        const ds4::Work wide = ds4::work_of(q, l, 131072, 24ull << 30), tight = ds4::work_of(q, l, 131072, 9ull << 30);
        CHECK(wide.lends && wide.rows > 8192 && !tight.lends && tight.rows == 8192);
        CHECK(tight.chunk > rows8k && wide.chunk < rows8k);
        CHECK(!ds4::work_of(q, l, 131072, 0).lends);                      // (a card not known: its own)
        q.format = "exl3";
        CHECK(!ds4::work_of(q, l, 131072, 24ull << 30).lends && ds4::work_of(q, l, 131072, 24ull << 30).chunk > rows8k);
        q.format = "gguf";
        const size_t slab = maya::ds4::chunk_work_bytes(g, 0, 0), r16 = maya::ds4::chunk_work_bytes(g, 0, 16384) - slab;
        CHECK(maya::ds4::chunk_pick(g, 0, 2 * r16, 0).rows == 16384 && maya::ds4::chunk_pick(g, 0, 2 * r16 - 1, 0).rows == 8192);

        // in host RAM: a third set of the chunk's rows, the ring's stage, the Engram rows' cache
        CHECK(wide.pinned > (uint64_t) g.vocab * g.dim * 2 + maya::ds4::chunk_pinned_bytes(g, wide.rows) + wide.rows * g.dim * 2 +
                                maya::ds4::ring_work_bytes(q.expert_max));
        CHECK(wide.engram == 256ull << 20);
        g.eg_layers = 0;
        CHECK(maya::ds4::engram_cache_bytes(g) == 0);

        // a window's bytes at no sizes: the fixed terms alone, 3 KiB of them the expert groups' and the counters
        CHECK(maya::ds4::window_work_bytes(maya::ds4::WorkGeo{}) == 229632 + 3072);
    }

    // ---- the experts' room on the card: what is free past the reserve, within the plan's slots
    CHECK(maya::ds4::expert_room(10e9, 2e9, 1.0, -1) == 8e9 && maya::ds4::expert_room(10e9, 2e9, 1.0, 5000000000) == 5e9);
    CHECK(maya::ds4::expert_room(10e9, 2e9, 0.5, 5000000000) == 4e9 && maya::ds4::expert_room(1e9, 2e9, 1.0, 5) == 0);

    // ---- the plan's experts the engine did not take: given to the growing conversations, and back
    {
        ds4::CacheRoom r;
        r.init(10, 100, 57);                                              // (43 free: four whole slots)
        CHECK(r.left == 40 && r.give(1) == 10 && r.give(25) == 30 && r.give(5) == 0);
        CHECK(r.take(9) == 0 && r.take(25) == 20 && r.take(100) == 20 && r.take(100) == 0 && r.left == 40);
        r.init(10, 50, 60);
        CHECK(r.give(10) == 0);
        ds4::CacheRoom none;
        CHECK(none.give(10) == 0 && none.take(10) == 0);
    }

    // ---- what is not served says so
    const std::string bad = root + "/bad";
    refuses(bad, {}, "one card", {0, 1});
    refuses(bad, {"ernie55"}, "ERNIE");
    refuses(bad, {"", "0,2,2,1,1,0", 3}, "layer 2 expert 3");
    refuses(bad, {"", "2,2,2,1,1,0"}, "without a KV source");
    refuses(bad, {"", "0,2,2"}, "compress_ratios");
    refuses(bad, {"", "0,2,2,1,1,0", -1, false}, "engram.bin");
    cfg.pack = root + "/nowhere";
    const sm::ModelSpec none = ds4::describe_host(cfg);
    CHECK(none.state.empty() && none.placement && none.placement->devices.empty() && !none.placement->notes.empty());
    cfg.pack = dir;

    // ---- the registration; without the engine's objects bind refuses by name
    ds4::register_ds4();
    const sm::Family* fam = sm::find_family("ds4");
    CHECK(fam != nullptr);
    if (fam) {
        const sm::Status st = fam->factory(cfg)->bind({});
        CHECK(!st.ok && st.message.find("SAGUARO_HOST_DS4") != std::string::npos);
    }

    // ---- the state through the host's Store
    {
        auto mem = saguaro::mem::make_host_part_memory();
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = 16, sc.max_cells = 4096;
        sc.dir = root + "/sessions";
        sc.identity = saguaro::conv::spec_identity(s, dir);
        fs::create_directories(sc.dir);
        const int64_t used = 301;   // (odd: inside a compressor's group)
        std::vector<std::vector<uint8_t>> want;
        auto live = [&](saguaro::conv::Record& r, size_t i, size_t& n) {
            const sm::StatePart& q = s.state[i];
            const sm::PartRegion& reg = q.tiers == sm::Tier::host ? r.views[i].host : r.views[i].vram;
            n = q.fixed_bytes ? (size_t) q.fixed_bytes : (size_t) used * q.bytes_per_cell;
            return (uint8_t*) reg.base;
        };
        auto same = [&](saguaro::conv::Record& r) {
            bool ok = true;
            for (size_t i = 0; i < s.state.size(); ++i) {
                size_t n = 0;
                const uint8_t* b = live(r, i, n);
                ok = ok && b != nullptr && n == want[i].size() && std::memcmp(b, want[i].data(), n) == 0;
            }
            return ok;
        };
        {
            saguaro::conv::Store st(s, *mem, sc);
            saguaro::conv::Record* r = st.create(0, err);
            CHECK(r != nullptr);
            if (r == nullptr) return 1;
            CHECK(st.ensure_cells(*r, 100, err));
            r->fed.assign((size_t) used, 7);
            CHECK(st.ensure_cells(*r, used, err));
            for (size_t i = 0; i < s.state.size(); ++i) {
                size_t n = 0;
                uint8_t* b = live(*r, i, n);
                for (size_t k = 0; k < n; ++k) b[k] = (uint8_t) (k * 31 + i * 7 + (k >> 8));
                want.emplace_back(b, b + n);
            }
            CHECK(st.park(*r, err));
            CHECK(st.make_resident(*r, err));
            CHECK(same(*r));
            CHECK(st.save(*r, err));
        }
        saguaro::conv::Store st2(s, *mem, sc);
        CHECK(st2.load_dir() == 1);
        for (auto& kv : st2.records()) {
            saguaro::conv::Record& r = *kv;
            CHECK(st2.make_resident(r, err));
            CHECK((int64_t) r.fed.size() == used);
            CHECK(same(r));
        }
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("ds4_pack_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
