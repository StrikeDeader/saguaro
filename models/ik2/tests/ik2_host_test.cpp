// models/ik2/tests/ik2_host_test.cpp - the family over the synthetic model (tests/ik2_synth_model.hpp): the geometry, the
// declared parts against the engine's sizes, the visits' addresses inside the parts, the placement, the refusals. No GPU.
#include "../../../app/model_host/host_ram.hpp"
#include "../../../tests/ik2_synth_model.hpp"
#include "ik2/ik2_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what);
}
static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// every visit's rows and histories inside its part, none overlapping, all of the part used
static void check_views(const fam::Geometry& g, const ModelSpec& s, int tp, int64_t ctx, int64_t cells) {
    std::vector<std::vector<uint8_t>> mem;
    std::vector<PartView> pv;
    for (const StatePart& p : s.state) {
        mem.emplace_back((size_t) (p.fixed_bytes + p.bytes_per_cell * (uint64_t) cells));
        PartView v;
        v.vram = {mem.back().data(), mem.back().size(), p.bytes_per_cell ? cells : 0, p.dev};
        pv.push_back(v);
    }
    std::string err;
    KvView kv{pv};
    const auto st = fam::visit_states(g, tp, ctx, kv, cells, err);
    expect(st.size() == (size_t) g.c.n_visit * tp, "a visit state per member and visit");
    if (st.size() != (size_t) g.c.n_visit * tp) return;
    const size_t KD = (size_t) (g.c.KV / tp) * g.c.D, row = KD * (size_t) fam::kv_value_bytes();
    for (int m = 0; m < tp; ++m) {
        std::set<std::pair<uint8_t*, size_t>> spans;
        size_t total = 0, part_bytes = 0;
        int full = 0;
        for (int i = 0; i < fam::kPartsPerMember; ++i) part_bytes += mem[(size_t) (m * fam::kPartsPerMember + i)].size();
        const StatePart& kp = s.state[(size_t) (m * fam::kPartsPerMember)];
        uint8_t* base = mem[(size_t) (m * fam::kPartsPerMember)].data();
        for (int v = 0; v < g.c.n_visit; ++v) {
            const auto& x = st[(size_t) (m * g.c.n_visit + v)];
            if (!g.sliding(v)) {   // the runtime's rule: run b at b x cells x bytes_per_cell / blocks
                const size_t run = (size_t) cells * (kp.bytes_per_cell / (uint64_t) kp.blocks);
                expect(x.k == base + (size_t) (2 * full) * run && x.v == base + (size_t) (2 * full + 1) * run, "a full visit's runs");
                expect(x.cap == cells, "a full visit's positions");
                ++full;
            } else expect(x.cap == fam::ring_rows(g, ctx), "a sliding visit's ring");
            const std::pair<void*, size_t> a[] = {{x.k, x.cap * row}, {x.v, x.cap * row}, {x.h_k, 12 * KD}, {x.h_v, 12 * KD},
                                                  {x.h_attn, 12 * (size_t) g.c.C}, {x.h_mlp, 12 * (size_t) g.c.C}};
            for (const auto& [p, n] : a) spans.insert({(uint8_t*) p, n}), total += n;
        }
        expect(spans.size() == (size_t) g.c.n_visit * 6 && total == part_bytes, "the visits use every byte of the parts");
        bool apart = true;
        const uint8_t* end = nullptr;
        for (const auto& [p, n] : spans) apart = apart && (!end || p >= end), end = p + n;
        expect(apart, "no two pieces overlap");
    }
    expect(fam::visit_states(g, tp, ctx, kv, cells + 1, err).empty() && has(err, "positions"), "a call past the region is refused");
    pv[0].split = 1;
    expect(fam::visit_states(g, tp, ctx, KvView{pv}, 1, err).empty() && has(err, "host memory"), "host rows are refused");
    pv[0].split = 0, pv.back().vram.dev = 7;
    expect(fam::visit_states(g, tp, ctx, KvView{pv}, 1, err).empty() && has(err, "card"), "a part on another card is refused");
}

static uint64_t plenty() { return uint64_t(1) << 40; }   // (not the machine's own: it may be busy)

// the experts in RAM: each one's bytes are the file's, in the slot's order; too little RAM is said, not taken
static void check_experts(const std::string& path, const fam::Geometry& g) {
    std::string err;
    saguaro::app::HostRam ram(saguaro::mem::PlanResult{});   // (before the experts: they go first)
    fam::HostExperts h;
    const bool opened = h.open(path, g, err, plenty, ram.book.ledger);
    expect(opened, err.c_str());
    if ((int) h.layers().size() != g.c.n_layer) return expect(false, "a layer each");
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto src = saguaro::artifact::GgufSource::create(path, err);
    bool same = true, pages = true;
    uint64_t bytes = 0;
    for (int l = 0; l < g.c.n_layer; ++l) {
        const auto& x = h.layers()[(size_t) l];
        pages = pages && (uintptr_t) x.base % 4096 == 0 && x.stride % 4096 == 0 && x.stride >= x.bytes;
        size_t at = 0;
        for (const char* role : {"gate_up", "down"})
            for (const auto& t : src->tensors()) {
                if (t.name != "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight") continue;
                const size_t one = (size_t) fam::tensor_bytes(t) / g.c.E;
                for (int e = 0; e < g.c.E; ++e)
                    same = same && !std::memcmp(x.base + (size_t) e * x.stride + at, file.data() + t.offset + (size_t) e * one, one);
                at += one;
            }
        expect(at == x.bytes, "an expert's bytes are its tensors' parts");
        bytes += x.bytes * (size_t) g.c.E;
    }
    expect(same, "every expert's bytes are the file's");
    expect(pages, "the layers start on whole pages");
    expect(bytes == g.expert_bytes, "all the experts");
    uint64_t held = 0;
    for (const auto& x : h.layers()) held += (uint64_t) x.stride * (uint64_t) g.c.E;
    expect(ram.experts() == held, "the host's ledger has them");
    fam::HostExperts tight;
    expect(!tight.open(path, g, err, [] { return uint64_t(1000); }) && has(err, "GiB of RAM"), "too little RAM is refused by name");

    // free RAM that cannot be read: the careful size, and the refusal says so
    maya::platform::RamProbePaths nothing;
    nothing.meminfo = "/nonexistent/meminfo";
    saguaro::experts::ExpertLayout x;
    expect(fam::expert_layout(path, g, x, err) && fam::HostExperts::fits(x, err, nullptr, nothing), "unknown RAM: a small model fits the careful size");
    x.n_expert = (decltype(x.n_expert)) ((3ull << 30) / 4096);
    err.clear();
    expect(!fam::HostExperts::fits(x, err, nullptr, nothing) && has(err, "4.0 GiB are assumed") && has(err, "unknown"), "unknown RAM is not unlimited, and is said");
}

// a failed open keeps nothing of itself or of an earlier one; the RAM is asked before the card is touched
static void check_failed_open(const std::string& path, const fam::Geometry& g) {
    std::string err;
    fam::HostExperts h;
    expect(h.open(path, g, err, plenty) && !h.layers().empty(), "a first open");
    int asked = 0;
    expect(!h.open(path, g, err, [&] { return asked++ ? 0 : uint64_t(1) << 40; }), "the RAM goes while they load");
    expect(asked > 1 && h.layers().empty(), "no layer of the memory given back is left");
    expect(h.open(path, g, err, plenty) && (int) h.layers().size() == g.c.n_layer, "opened again");

    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    const ModelSpec s = fam::describe(g, cfg);
    const auto none = [] { return uint64_t(1000); };
    expect(fam::ram_for_experts(cfg, g, s, err, none), "no plan: asked at the load");
    cfg.cache_slots = {12};
    expect(fam::ram_for_experts(cfg, g, s, err, none), "every expert on the card: no RAM asked");
    cfg.cache_slots = {11};
    err.clear();
    expect(!fam::ram_for_experts(cfg, g, s, err, none) && has(err, "GiB of RAM"), "one off the card and no RAM: refused");
    expect(fam::ram_for_experts(cfg, g, s, err, [] { return uint64_t(1) << 40; }), "with RAM: taken");
    cfg.expert_ram_bytes = (int64_t) s.placement->expert_ram_bytes - 1;
    expect(!fam::ram_for_experts(cfg, g, s, err, [] { return uint64_t(1) << 40; }) && has(err, "the plan has"), "a grant that is short: refused before the card");
}

// what a load holds beside weights and cache is in the plan
static void check_buffers(const std::string& path, const fam::Geometry& g) {
    ::unsetenv("SAGUARO_IK2_STAGE"), ::unsetenv("SAGUARO_IK2_ROOM_MB");
    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    const DevicePlace d = fam::describe(g, cfg).placement->devices[0];
    // one expert: 12288 values, 6912 bytes as NVFP4 (layers 0 - 2), 13056 as Q8_0 (layer 3)
    expect(g.layer_expert == std::vector<uint64_t>({6912, 6912, 6912, 13056}), "an expert's bytes a layer");
    const uint64_t rest = (1ull << 30) + 32 * 12, K = (uint64_t) g.c.K, mib2 = 2ull << 20;
    expect(d.cache_stream_bytes == rest + mib2 + K * (13056 + 8), "a looped core: one stage, of its largest expert");
    fam::Geometry flat = g;
    flat.c.n_pass = 1;
    expect(fam::offload_bytes(flat) == rest + 2 * mib2 + K * (6912 + 13056 + 16), "no loop: a stage a size");
    ::setenv("SAGUARO_IK2_STAGE", "64", 1);
    expect(fam::offload_bytes(g) == rest + mib2 + 64 * (13056 + 8), "a wider stage by hand");
    ::unsetenv("SAGUARO_IK2_STAGE");
    expect(d.host_bytes >= 56ull * 2048 * K + 2048 * 4 * 64, "the pinned staging of a chunk");
    // the dense products' FP16 decode and, on Pascal, its F32 upcast
    fam::Geometry wide = g;
    wide.c.d_rel += 64;
    const uint64_t T = 2048, H = (uint64_t) g.c.H, C = (uint64_t) g.c.C;
    expect(fam::work_bytes(wide, 4096, 1) >= fam::work_bytes(g, 4096, 1) + 4 * T * H * 64 + 2 * H * 64 * C, "a layer's decode buffer counts");
    expect(fam::work_bytes(g, 4096, 1, true) > fam::work_bytes(g, 4096, 1) + 4 * T * C, "Pascal's upcasts count");
    // ... in the plan too, on every card not known to be newer (at a context where the list is over the engine's reserve)
    cfg.max_context = 1 << 20;
    cfg.topology.devices.resize(1);
    cfg.topology.devices[0].vram_bytes = 1ull << 40;
    fam::Geometry tall = g;
    tall.c.H = 64;
    const uint64_t unknown = fam::describe(tall, cfg).placement->devices[0].work_bytes;
    cfg.topology.devices[0].cc_major = 7;
    const uint64_t t4 = fam::describe(tall, cfg).placement->devices[0].work_bytes;
    expect(t4 == fam::work_bytes(tall, 1 << 20, 1) && unknown == fam::work_bytes(tall, 1 << 20, 1, true), "an unknown card is planned as Pascal");
}

static void check_strata(const std::string& path) {
    { std::ofstream(path + ".strata", std::ios::binary).write("STRATA\0\1", 8) << std::string(8192, '\0'); }
    fam::Geometry g;
    std::string err;
    expect(!fam::read_geometry(path + ".strata", g, err) && has(err, "Strata pack"), "a Strata pack is refused by name");
    std::filesystem::remove(path + ".strata");
}

int main() {
    ::unsetenv("SAGUARO_IK2_KV");
    std::string err;
    const std::string path = (std::filesystem::temp_directory_path() / ("ik2_host_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    expect(err.empty(), "the synthetic model is written");
    fam::Geometry g;
    const bool read = fam::read_geometry(path, g, err);
    expect(read, err.c_str());
    check_strata(path);
    expect(g.c.n_layer == 4 && g.c.n_visit == 6 && g.c.n_pass == 2, "4 layers, 6 visits");
    expect(g.visit_layer == std::vector<int>({0, 1, 2, 3, 2, 3}), "the core's layers twice");
    expect(g.n_full == 3 && g.n_slide == 3, "3 full and 3 sliding visits");
    // the experts: layers 0-2 NVFP4 (36 bytes a 64), layer 3 Q8_0 (34 a 32); 3 x (2 F C + C F) values a layer
    const uint64_t vals = 3 * 3 * 64 * 64;
    expect(g.expert_bytes == 3 * (vals / 64 * 36) + vals / 32 * 34, "the experts' bytes");

    ModelConfig cfg;
    cfg.pack = path, cfg.max_context = 4096, cfg.devices = {0};
    fam::register_ik2();
    const Family* f = find_family("ik2");
    expect(f != nullptr, "registered");
    ModelSpec s = f->describe(cfg);
    expect(s.info.family == "ik2" && s.info.vocab == 64 && s.info.layers == 4, "the identity");
    expect(s.state.size() == 3 && s.placement && s.placement->devices.size() == 1, "one card: three parts");
    expect(s.state[0].bytes_per_cell == 2 * 3 * 32 * 2 && s.state[0].blocks == 6, "kv_global: FP16 K and V of 3 visits");
    expect(s.state[1].fixed_bytes == 2ull * 3 * (16 + 2048) * 32 * 2, "kv_ring: window + chunk rows of 3 visits");
    expect(s.state[2].fixed_bytes == 6ull * 3 * (2 * 32 + 2 * 64) * 4, "conv_hist: every visit's four histories");
    const DevicePlace& d0 = s.placement->devices[0];
    expect(d0.weight_bytes == g.dense_bytes && d0.cache_slots == 4 * 3, "one card: the dense weights, the experts as a cache");
    expect((uint64_t) d0.cache_slots * d0.cache_slot_bytes >= g.expert_bytes && d0.host_bytes == fam::pinned_bytes(g), "the slots hold them all");
    expect(s.placement->expert_ram_bytes == g.expert_bytes + 12 * 4096 && s.placement->expert_ram_whole, "the RAM they would take: all of them");
    expect(s.placement->logits_dev == 0 && s.caps.drafts.empty() && !s.caps.images && !s.caps.kv_host_tier, "nothing unfinished is declared");
    check_views(g, s, 1, 4096, 100);

    ::setenv("SAGUARO_IK2_KV", "fp8", 1);
    ModelSpec s8 = f->describe(cfg);
    expect(s8.state[0].bytes_per_cell * 2 == s.state[0].bytes_per_cell, "FP8 K/V is half");
    check_views(g, s8, 1, 4096, 64);
    ::setenv("SAGUARO_IK2_KV", "q4", 1);
    expect(f->describe(cfg).placement->devices.empty(), "q4 K/V is not placed");
    ::unsetenv("SAGUARO_IK2_KV");

    // the pair: the synthetic heads (4 x 16) do not split in whole 128-value rows, as the engine refuses; wider heads do
    cfg.devices = {0, 1};
    ModelSpec s2 = f->describe(cfg);
    expect(s2.placement->devices.empty() && has(s2.placement->notes.at(0), "do not divide"), "a pair the heads do not split over");
    fam::Geometry g2 = g;
    g2.c.H = 16;
    s2 = fam::describe(g2, cfg);
    expect(s2.placement->layout == "tp2" && s2.placement->devices.size() == 2 && s2.state.size() == 6, "the pair: three parts a card");
    expect(s2.state[3].dev == 1 && s2.state[3].bytes_per_cell * 2 == s.state[0].bytes_per_cell, "half the K/V heads a card");
    expect(s2.placement->devices[1].weight_bytes == g.dense_bytes + g.expert_bytes / 2, "half the experts a card");
    check_views(g2, s2, 2, 4096, 100);
    cfg.layout = "layer-split";
    expect(f->describe(cfg).placement->layout == "none", "an unknown layout is refused");
    cfg.layout.clear(), cfg.devices = {1};
    expect(has(f->describe(cfg).placement->notes.at(0), "VISIBLE"), "a card past the first: by the visible-devices setting");
    check_experts(path, g);
    check_failed_open(path, g);
    check_buffers(path, g);
    cfg.devices = {0};
    expect(fam::host_keep(s, 0, 4096, 2) > fam::host_keep(s, 0, 4096, 1) + s.state[0].bytes_per_cell * 4096, "a second chat's state is kept free too");

    auto m = f->factory(cfg);
    ReadCtx rc;
    const int32_t t = 1;
    expect(has(m->prefill(SeqView{}, {&t, 1}, rc).message, "not bound"), "a read before bind is refused");
#ifndef IK2_MODEL_ENGINE
    expect(has(m->bind({}).message, "no Inkling 2 kernels"), "a CPU build refuses to bind");
#endif
    cfg.pack = path + ".none";
    expect(f->describe(cfg).state.empty() && !f->factory(cfg)->bind({}).ok, "a missing file: the empty spec, bind names it");
    std::filesystem::remove(path);
    std::printf("ik2_host_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
