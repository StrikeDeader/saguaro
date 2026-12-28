// models/qfn/tests/qfn_spec_test.cpp - PLAN-p4-qfn-model-1 part 1: the QFN family's declaration
// (models/qfn/qfn_spec.hpp) pinned: the state parts of one stage and the conversation's own (seq, the drafter's K/V and
// scales), the per-cell and fixed figures for both shapes the engine runs - Qwen4-35B-A3B and Flash-Next - as explicit
// constants read off the engine's carve, the run structure, the tiers with and without the streamed K/V, the caps, the
// answer_reserve and describe()/describe_config()'s totality.  CPU only, synthetic geometry.
//
// Build (standalone, the house pattern for a pure-header unit; model.hpp needs C++20's std::span):
//   g++ -std=c++20 -O2 -I models -I include -I engines/qfn/include -I runtime/mem/include
//       -I runtime/exec/include -I runtime/sample/include models/qfn/tests/qfn_spec_test.cpp -o qfn_spec_test
// (registered as a ctest target too - models/qfn/CMakeLists.txt's MAYA_BUILD_TESTS block.)
#include "qfn/card_room.hpp"
#include "qfn/qfn_spec.hpp"

#include "saguaro_qfn/core/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using saguaro::model::qfn::Geometry;
using saguaro::model::qfn::state_parts;
using saguaro::model::qfn::describe;
using saguaro::model::qfn::describe_config;
using saguaro::model::qfn::empty_spec;
using saguaro::model::qfn::read_geometry;
using saguaro::model::qfn::kFamily;
namespace sm = saguaro::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static void check_eq(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %llu, want %llu)\n", what, (unsigned long long) got,
                     (unsigned long long) want);
        ++failures;
    }
}

static const sm::StatePart* by_name(const std::vector<sm::StatePart>& parts, const std::string& name) {
    for (const sm::StatePart& p : parts)
        if (p.name == name) return &p;
    return nullptr;
}

// One shape's declaration: the parts, the binding's order and names, the per-cell and fixed figures
// as explicit constants, the run structure and the tiers.
static void check_shape(const strata::core::ModelGeometry& g, const char* shape, uint64_t kv_q8_cell,
                        uint64_t kv_scale_cell, uint64_t pooled_cell, uint64_t gdn, uint64_t ple_hist, uint64_t indexer_tail) {
    Geometry geo;
    geo.g = g;
    geo.architecture = "qwen4exp";
    geo.name = "test-" + std::string(shape) + ".gguf";
    const sm::ModelSpec s = describe(geo);

    // the identity (the pack's facts; the trained context the engine names)
    check(s.info.family == kFamily, "the family is qfn");
    check(s.info.architecture == "qwen4exp", "the architecture is qwen4exp");
    check_eq((uint64_t) s.info.trained_context, 262144, "the trained context is 262144");
    check_eq((uint64_t) s.info.vocab, (uint64_t) g.n_vocab, "the vocab is the geometry's");
    check_eq((uint64_t) s.info.layers, (uint64_t) g.n_layers, "the layers are the geometry's");

    // one stage's six parts, then the conversation's own (qfn_state.cpp's kNames)
    static const char* kNames[9] = {"kv_q8", "kv_scale", "pooled", "gdn", "ple_hist", "indexer_tail", "seq", "mtp_kv", "mtp_scale"};
    check_eq(s.state.size(), 9, "nine state parts");
    for (int i = 0; i < 9 && i < (int) s.state.size(); ++i) {
        std::string what = std::string("part ") + std::to_string(i) + " is " + kNames[i] + " (" + shape + ")";
        check(s.state[i].name == kNames[i], what.c_str());
        check(s.state[i].in_place == (s.state[i].name != "seq"), "the engine's parts grow in place");
    }

    // the per-cell parts: the session's figures (cited at each part in qfn_spec.hpp), the run structure,
    // the card as a whole, never both shapes at once (model.hpp's StatePart)
    const sm::StatePart* kv_q8 = by_name(s.state, "kv_q8");
    const sm::StatePart* kv_scale = by_name(s.state, "kv_scale");
    const sm::StatePart* pooled = by_name(s.state, "pooled");
    const sm::StatePart* mtp_kv = by_name(s.state, "mtp_kv");
    const sm::StatePart* mtp_scale = by_name(s.state, "mtp_scale");
    check(kv_q8 && kv_scale && pooled && mtp_kv && mtp_scale, "the per-cell parts are named");
    if (kv_q8) {
        check_eq(kv_q8->bytes_per_cell, kv_q8_cell, "kv_q8 is the QSA layers' int8 K+V a cell");
        check_eq(kv_q8->fixed_bytes, 0, "kv_q8 is per cell");
        check(kv_q8->tiers == sm::Tier::vram && !kv_q8->pinned, "kv_q8 lies on the card");
        check_eq((uint64_t) kv_q8->blocks, (uint64_t) (2 * g.n_qsa_layers()), "kv_q8 runs one per (QSA layer, side)");
    }
    if (kv_scale) {
        check_eq(kv_scale->bytes_per_cell, kv_scale_cell, "kv_scale is the QSA layers' FP16-per-64 scales a cell");
        check_eq((uint64_t) kv_scale->blocks, (uint64_t) (2 * g.n_qsa_layers()), "kv_scale runs as kv_q8's");
    }
    if (pooled) {
        check_eq(pooled->bytes_per_cell, pooled_cell, "pooled is the QSA layers' fp32 pooled keys a cell");
        check_eq((uint64_t) pooled->blocks, (uint64_t) g.n_qsa_layers(), "pooled runs one per QSA layer");
    }
    if (mtp_kv && mtp_scale) {   // one QSA layer's
        check_eq(mtp_kv->bytes_per_cell, kv_q8_cell / (uint64_t) g.n_qsa_layers(), "mtp_kv is one layer's int8 K+V a cell");
        check_eq(mtp_scale->bytes_per_cell, kv_scale_cell / (uint64_t) g.n_qsa_layers(), "mtp_scale is one layer's scales a cell");
        check(mtp_kv->blocks == 2 && mtp_scale->blocks == 2, "the drafter's runs: K, V");
    }
    // the streamed K/V (--kv-resident): in pinned RAM, the pooled keys stay on the card
    const std::vector<sm::StatePart> streamed = state_parts(geo, {}, true);
    for (const sm::StatePart& p : streamed) {
        const bool kv = p.name == "kv_q8" || p.name == "kv_scale" || p.name == "mtp_kv" || p.name == "mtp_scale";
        check(p.pinned == kv && (p.tiers == sm::Tier::host) == (kv || p.name == "seq"), "the streamed K/V lies in pinned RAM");
    }

    // every per-cell part's runs are equal (the store's run-major layout: bytes_per_cell / blocks exactly, or the
    // session file comes out runs x used x (bytes_per_cell / blocks) bytes - short of its declared size): the
    // store's rule
    for (const sm::StatePart& p : s.state)
        if (p.bytes_per_cell != 0)
            check(p.bytes_per_cell % (uint64_t) std::max(1, p.blocks) == 0,
                  "a per-cell part's runs are equal (blocks divides bytes_per_cell)");

    // the fixed parts: the session's figures for this shape (the engine's carve, cited in qfn_spec.hpp)
    const sm::StatePart* gdn_p = by_name(s.state, "gdn");
    const sm::StatePart* ple = by_name(s.state, "ple_hist");
    const sm::StatePart* tail = by_name(s.state, "indexer_tail");
    check(gdn_p && ple && tail, "the fixed parts are named");
    if (gdn_p) {
        check_eq(gdn_p->fixed_bytes, gdn, "gdn is the session's GDN recurrence state and conv history for this shape");
        check_eq(gdn_p->bytes_per_cell, 0, "gdn is fixed");
        check(gdn_p->tiers == sm::Tier::vram, "gdn lives on the device");
    }
    if (ple) check_eq(ple->fixed_bytes, ple_hist, "ple_hist is the session's PLE history for this shape");
    if (tail) check_eq(tail->fixed_bytes, indexer_tail, "indexer_tail is the session's tails+dead for this shape");

    // every fixed part is fixed, every per-cell part is per cell (a part is never both - model.hpp)
    for (const sm::StatePart& p : s.state) {
        const bool per_cell = p.bytes_per_cell != 0;
        const bool fixed = p.fixed_bytes != 0;
        check(!(per_cell && fixed), "a part is per cell or fixed, never both");
        if (p.name == "gdn" || p.name == "ple_hist" || p.name == "indexer_tail")
            check(fixed && !per_cell, "the fixed parts are fixed");
    }

    // the caps (QFN's today), the compiled answer_reserve (the table's qfn row) and the determinism class
    check(s.caps.read_beside && s.caps.keep_read && s.caps.layer_pause, "the read caps");
    check(s.caps.images, "the family has a vision tower");
    check(s.caps.kv_host_tier, "the K/V host tier (the streaming window)");
    check(s.caps.parallel.size() == 2 && s.caps.parallel[0] == sm::ParallelMode::layer_split &&
              s.caps.parallel[1] == sm::ParallelMode::cpu_lane,
          "the parallel shapes are the layer split and the CPU lane");
    check(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::mtp, "the drafter is the MTP head");
    check(s.caps.turbo.size() == 2 && s.caps.turbo[0] == "drop" && s.caps.turbo[1] == "skip",
          "the Turbo features are the engine's own names");
    check_eq((uint64_t) s.answer_reserve, 32768, "the answer_reserve is the table's qfn row");
    check(s.det == sm::DeterminismClass::E1, "the determinism class is E1");
    check(!s.placement.has_value(), "the family reports no placement until the split search prices one");

    // the unsized weight groups (the pack's tensors size them at bind - the DS4 unit-1 precedent)
    check(s.must.size() == 1 && s.must[0].name == "dense" && s.must[0].bytes == 0,
          "the dense group is declared, unsized");
    check(s.experts.size() == 1 && s.experts[0].n == (int) g.n_expert && s.experts[0].bytes_per_expert == 0,
          "the expert group is declared, unsized");
}

int main() {
    // Qwen4-35B-A3B (qwen4_35b_a3b()): 40 layers -> 10 QSA / 30 GDN, n_head_kv 2, head_dim 256,
    // idx_key_dim 128, idx_block 4, ssm 128 x 32, conv channels 8192, n_embd 2048, hc 4:
    //   kv_q8 10 * 2*2*256 = 10,240 a cell; kv_scale 10 * 2*2*4*2 = 320; pooled 10 * 128*4/4 = 1,280
    //   gdn 30 * (128*32*128 + 8192*3) * 4 = 65,863,680; ple_hist 9 * 4*2048*4 = 294,912; indexer_tail 10 * 2048 = 20,480
    check_shape(strata::core::qwen4_35b_a3b(), "Qwen4-35B-A3B", 10240, 320, 1280, 65863680ull, 294912ull, 20480ull);
    // Flash-Next (the default ModelGeometry): 48 layers -> 12 QSA / 36 GDN, ssm 128 x 48, conv channels
    // 10240, n_embd 2560:
    //   kv_q8 12 * 1024 = 12,288 a cell; kv_scale 12 * 32 = 384; pooled 12 * 128 = 1,536
    //   gdn 36 * (128*48*128 + 10240*3) * 4 = 117,669,888; ple_hist 9 * 4*2560*4 = 368,640; indexer_tail 12 * 2048 = 24,576
    check_shape(strata::core::ModelGeometry{}, "Flash-Next", 12288, 384, 1536, 117669888ull, 368640ull, 24576ull);

    // describe() is total: a pack that will not read lands the empty spec (the family's identity, zeros),
    // and bind() names the error (ARCH 3)
    {
        const sm::ModelSpec e = empty_spec();
        check(e.info.family == kFamily && e.info.architecture == "qwen4exp", "the empty spec carries the identity");
        check(e.state.empty() && e.must.empty() && e.experts.empty(), "the empty spec declares nothing else");
        sm::ModelConfig cfg;
        cfg.pack = "models/qfn/tests/no-such-pack.gguf";
        const sm::ModelSpec s = describe_config(cfg);
        check(s.info.family == kFamily && s.state.empty(), "describe_config lands the empty spec on a bad pack");
        Geometry geo;
        std::string err;
        bool threw = false;
        try {
            read_geometry(cfg.pack, geo, err);
        } catch (const std::exception&) {
            threw = true;   // the engine's reader throws on an unreadable file; describe_config catches it
        }
        check(threw, "read_geometry throws on a pack that is not there (describe_config lands the empty spec)");
    }

    // a full card before a read: graphs, then experts, then a refusal with an error
    {
        constexpr uint64_t mib = 1ull << 20, want = 128 * mib;
        struct Card { uint64_t free, graphs, experts; int freed = 0, gave = 0; };
        const auto ask = [&](Card& c, std::string& err) {
            uint64_t had = 0, has = 0;
            const bool ok = saguaro::model::qfn::make_card_room(3, want, [&] { return c.free; },
                [&] { ++c.freed, c.free += c.graphs, c.graphs = 0; },
                [&](uint64_t n) { ++c.gave; const uint64_t g = std::min(c.experts, n - c.free); c.free += g, c.experts -= g; }, had, has, err);
            check(has == c.free, "card room: tells what is free");
            return ok;
        };
        std::string err;
        Card roomy{200 * mib, 50 * mib, 900 * mib};
        check(ask(roomy, err) && roomy.freed == 0 && roomy.gave == 0, "card room: nothing goes from a card with room");
        Card graphs{10 * mib, 300 * mib, 900 * mib};
        check(ask(graphs, err) && graphs.freed == 1 && graphs.gave == 0, "card room: graphs are enough, no expert goes");
        Card experts{0, 20 * mib, 900 * mib};
        check(ask(experts, err) && experts.free == want && experts.experts == 792 * mib, "card room: experts give the rest, no more");
        Card tight{0, 0, 40 * mib};
        check(ask(tight, err) && err.empty(), "card room: under the wish but enough for a launch");
        Card full{0, 8 * mib, 8 * mib};
        check(!ask(full, err) && full.freed == 1 && full.gave == 1, "card room: a card with nothing left refuses the read");
        check(err.find("card 3") != std::string::npos && err.find("out of memory") != std::string::npos, "card room: the error names the card");
        full.experts = 900 * mib;
        check(ask(full, err), "card room: the next read asks again");
    }

    // three seats' windows of 322 MiB on a 9070 XT's figures: once the card is down to what it keeps, the experts give
    {
        using saguaro::model::qfn::experts_give;
        using saguaro::model::qfn::host_reserve_mib;
        uint64_t free = 1443, experts = 9400;
        const uint64_t keep = 990;
        for (int step = 0; step < 24; ++step) {
            const uint64_t give = experts_give(free, 40, keep);
            free += give, experts -= give;
            free -= 40;
            check(free >= keep, "chats grow: what the card keeps stays free");
        }
        check(free == keep && 9400 - experts == 960 - (1443 - keep), "chats grow: the experts give what was not free, no more");
        check(experts_give(1000, 40, 960) == 0 && experts_give(100, 40, 500) == 440, "a card short already is made up for");
        check(host_reserve_mib(512, 1024, 288) == 736 && host_reserve_mib(2000, 1024, 288) == 2000 && host_reserve_mib(512, 0, 288) == 512,
              "ROCm's least reserve stands beside the chats' room, not in it");
    }

    if (failures != 0) {
        std::fprintf(stderr, "qfn_spec_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qfn_spec_test: OK\n");
    return 0;
}