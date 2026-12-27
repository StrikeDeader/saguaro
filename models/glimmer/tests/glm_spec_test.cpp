// GL1.1's declaration test: the family's describe() bridge (glm_spec.hpp) against the tiny pack's known
// numbers - the caps (PLAN-glimmer section 7), the must weights (the trunk's per-layer bytes and the
// head, re-derived from the tiny geometry independently of the loader), the state parts (the plan's
// section 3 table: the global K/V in the trained INT4 default, the local rings' fixed bytes, the
// drafter's rings and taps), the scratch estimate, E1 and the compiled answer_reserve.  Plus the no-
// drafter pack's shape (the model file alone) and the empty spec's totality.  No GPU, no engine: the
// declaration is pure (ARCH 3).
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_spec.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace lk = glimmer::loader;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

// The tiny geometry's own numbers (tools/glimmer/geometry.py: E 128, V 256, FF 256, 4 layers = 3 local
// + 1 global, 2 Q : 1 KV heads of 64, window 2048; the drafter 2 layers, 2 taps), re-derived here
// independently of the loader - the declaration's arithmetic is the declaration's.
static const int64_t E = 128, V = 256, FF = 256, NL = 4, NL_LOCAL = 3, NL_GLOBAL = 1;
static const int64_t NH = 2, NKV = 1, HD = 64, WINDOW = 2048;
// one layer's bytes, F32: the six norm rows (128+128+64+64+128+128) and the eight matmuls
// (q 128x128, k 128x64, v 128x64, gate 128x128, o 128x128, up 128x256, ffn_gate 128x256,
// ffn_down 256x128), all x 4 bytes
static const int64_t PER_LAYER = (640 + 163840) * 4;
static const int64_t HEAD_BYTES = V * E * 4;
// the plan's section 3 state figures at the tiny geometry (the loader's, in the production formats):
// the global K/V per token (1 global layer x K+V x 1 head x (hd/2 codes + hd/32 x 4 scale/offset)),
// the local rings' fixed bytes (3 layers x (window+16) x K+V x 1 head x hd x FP16), the drafter's rings
// (2 layers x K+V x 1 head x hd x FP16 x window) and its taps (2 x embd x 2 bytes a pending position)
static const int64_t KV_GLOBAL_PER_CELL = NL_GLOBAL * 2 * NKV * (HD / 2 + (HD / 32) * 4);
static const int64_t KV_LOCAL_FIXED = NL_LOCAL * (WINDOW + 16) * 4 * NKV * HD;
static const int64_t DRAFTER_KV_FIXED = 2 * 4 * NKV * HD * WINDOW;
static const int64_t DRAFTER_TAPS = 2 * E * 2;
// what the tiny pack DECLARES (glm_spec.hpp's kv_formats: an F32 pack runs F32 K/V): the global K/V in
// F32 (1 x K+V x 1 head x hd x 4), the F32 rings, and the drafter's ring in the library's f32 form
// (2 layers x K+V x 1 head x (window + block 16) x hd x 4); no taps part (the taps are step scratch)
static const int64_t F32_GLOBAL_PER_CELL = NL_GLOBAL * 2 * NKV * HD * 4;
static const int64_t F32_LOCAL_FIXED = NL_LOCAL * 2 * (WINDOW + 16) * NKV * HD * 4;
static const int64_t DRAFTER_RING_F32 = 2 * 2 * NKV * (WINDOW + 16) * HD * 4;

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    try {
        // ---- the tiny pack (model + the drafter beside it; no mmproj) ----
        lk::Pack p = lk::load_pack(fixture("tiny-glimmer.gguf"), "", "");
        CHECK(p.has_drafter, "the tiny pack carries the drafter beside the model");
        CHECK(!p.mmproj.present, "the tiny pack has no mmproj");
        const sm::ModelSpec s = sg::describe(p);

        // the identity (the loader's geometry, through the bridge)
        CHECK(s.info.family == "glimmer", "family %s", s.info.family.c_str());
        CHECK(s.info.architecture == "muse-glimmer", "architecture %s", s.info.architecture.c_str());
        CHECK(s.info.name == "Muse Glimmer tiny", "name %s", s.info.name.c_str());
        CHECK(s.info.vocab == V && s.info.layers == NL && s.info.trained_context == 4096,
              "vocab %lld layers %lld context %lld", (long long) s.info.vocab, (long long) s.info.layers,
              (long long) s.info.trained_context);

        // the caps (PLAN-glimmer section 7)
        CHECK(s.caps.read_beside && s.caps.keep_read && s.caps.layer_pause, "the read's caps");
        CHECK(s.caps.images == p.mmproj.present, "images follows the pack's mmproj");
        CHECK(s.caps.kv_host_tier, "the global K/V's host tier (GL1.3 fills it)");
        CHECK(s.caps.parallel.size() == 3 && s.caps.parallel[0] == sm::ParallelMode::tp &&
                  s.caps.parallel[1] == sm::ParallelMode::layer_split &&
                  s.caps.parallel[2] == sm::ParallelMode::cpu_lane,
              "parallel = {tp, layer_split, cpu_slice}");
        CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::dflash, "drafts = {dflash}");
        CHECK(s.caps.turbo.empty(), "turbo = {} (Q14)");

        // the must weights: the trunk per layer (re-derived) + the head (one tensor, the empty range)
        CHECK(s.must.size() == 2, "must has the trunk and the head");
        CHECK(s.must[0].name == "trunk" && s.must[0].bytes == PER_LAYER && s.must[0].quant == "F32" &&
                  s.must[0].layers.begin == 0 && s.must[0].layers.end == (int) NL,
              "trunk: %llu bytes per layer over [%d, %d), quant %s", (unsigned long long) s.must[0].bytes,
              s.must[0].layers.begin, s.must[0].layers.end, s.must[0].quant.c_str());
        CHECK(s.must[1].name == "head" && s.must[1].bytes == HEAD_BYTES && s.must[1].layers.begin == 0 &&
                  s.must[1].layers.end == 0,
              "head: %llu bytes, the empty range (one vocab-split tensor, not per-layer)",
              (unsigned long long) s.must[1].bytes);
        CHECK(s.experts.empty(), "a dense family declares no experts");

        // the state parts (the plan's section 3 table; DRAFT-3), in the formats the pack runs
        CHECK(s.state.size() == 3, "the state has kv_global, kv_local, drafter_kv");
        const sg::KvFormats fm = sg::kv_formats(p);
        CHECK(fm.ring == maya::kernels::kGlmKvF32 && fm.global == maya::kernels::kGlmKvF32,
              "an F32 pack runs F32 rings and F32 global K/V (the f32 path)");
        const sm::StatePart& kvg = s.state[0];
        CHECK(kvg.name == "kv_global" && kvg.tiers == sm::Tier::both &&
                  kvg.bytes_per_cell == (uint64_t) F32_GLOBAL_PER_CELL && kvg.fixed_bytes == 0 &&
                  kvg.layers.begin == 0 && kvg.layers.end == (int) NL,
              "kv_global: %llu B/cell, vram + host", (unsigned long long) kvg.bytes_per_cell);
        const sm::StatePart& kvl = s.state[1];
        CHECK(kvl.name == "kv_local" && kvl.tiers == sm::Tier::vram && kvl.bytes_per_cell == 0 &&
                  kvl.fixed_bytes == (uint64_t) F32_LOCAL_FIXED,
              "kv_local: %llu B fixed", (unsigned long long) kvl.fixed_bytes);
        const sm::StatePart& dkv = s.state[2];
        CHECK(dkv.name == "drafter_kv" && dkv.tiers == sm::Tier::vram && dkv.bytes_per_cell == 0 &&
                  dkv.fixed_bytes == (uint64_t) DRAFTER_RING_F32,
              "drafter_kv: %llu B fixed (the library's f32 ring)", (unsigned long long) dkv.fixed_bytes);
        // the production formats' layout arithmetic is the plan's table (the loader's figures, below)
        CHECK(sg::global_bytes_per_cell(p.geo, glimmer::kernels::kGlmKvInt4G32) == KV_GLOBAL_PER_CELL &&
                  sg::local_fixed_bytes(p.geo, maya::kernels::kGlmKvF16) == KV_LOCAL_FIXED,
              "the INT4-g32 global / FP16 ring layouts give the plan's per-cell / fixed figures");

        // the scratch: the per-slot figure times the shape's slots, a read's 16 at the least
        CHECK(s.scratch != nullptr, "the scratch function is set");
        const uint64_t per_slot = sg::per_slot_bytes(p.geo, 2, false);
        const int64_t qdim = NH * HD, kdim = NKV * HD;
        const int64_t f32 = (7 * E + 5 * qdim + 3 * kdim + 3 * FF + 2 * E + E) * 4;
        CHECK(per_slot >= (uint64_t) f32, "the per-slot figure covers the f32 buffers and the taps");
        CHECK(sg::per_slot_bytes(p.geo, 2, true) > per_slot, "the q8_1 path adds its forms");
        CHECK(s.scratch(sm::StepShape{1, 1}) == 16 * per_slot && s.scratch(sm::StepShape{4, 8}) == 32 * per_slot &&
                  s.scratch(sm::StepShape{0, 0}) == 16 * per_slot,
              "scratch scales with the shape's slots, a read's 16-slot sub-batch at the least");

        // the compiled declaration
        CHECK(s.det == sm::DeterminismClass::E1, "det E1 (the G2 bar, not greedy identity)");
        CHECK(s.answer_reserve == 32768, "answer_reserve %lld (the plan's compiled value)",
              (long long) s.answer_reserve);
        CHECK(!s.vision.has_value(), "no vision spec without an mmproj");
        // with one: the host announces pictures (served) and books the encode's loan on the card (host_plan's picture_facts)
        p.mmproj.present = true;
        const sm::ModelSpec vs = sg::describe(p);
        p.mmproj.present = false;
        CHECK(vs.caps.images && vs.vision.has_value() && vs.vision->served && vs.vision->on_card && vs.vision->peak_bytes > 0 &&
                  vs.vision->tokens_per_picture == 4096,
              "with an mmproj the family serves pictures, on the card");

        // the bridge's consistency: the seat's figures are the loader's own
        const lk::ModelSpec ls = lk::describe(p.geo, lk::quant_for(p.model.dominant), &p.model.tensor_types,
                                              p.has_drafter ? &p.dgeo : nullptr,
                                              p.has_drafter ? lk::quant_for(p.drafter.dominant) : lk::Quant{},
                                              p.has_drafter ? &p.drafter.tensor_types : nullptr);
        CHECK(ls.per_layer == PER_LAYER && ls.head_bytes == HEAD_BYTES,
              "the loader's per-layer %lld / head %lld match the re-derivation", (long long) ls.per_layer,
              (long long) ls.head_bytes);
        CHECK(ls.kv_global_int4 == KV_GLOBAL_PER_CELL && ls.kv_local_fixed == KV_LOCAL_FIXED &&
                  ls.drafter_kv_fixed == DRAFTER_KV_FIXED && ls.drafter_taps_bytes == DRAFTER_TAPS,
              "the loader's state figures match the plan's table at the tiny geometry");

        // ---- the model file alone: no drafter, so no dflash capability and no drafter state ----
        {
            lk::Pack solo;
            lk::ModelFile m = lk::load_model(fixture("tiny-glimmer.gguf"));
            solo.model = std::move(m.L);   // the GgufFile rides with it (the tensors point into its map)
            solo.geo = m.geo;
            const sm::ModelSpec s2 = sg::describe(solo);
            CHECK(s2.caps.drafts.empty(), "the model alone declares no drafts");
            CHECK(s2.state.size() == 2, "the model alone declares kv_global + kv_local");
            CHECK(s2.info.layers == NL, "the model alone still declares the trunk");
        }

        // ---- the FFN matrices a short card reads from host memory: what leaves the card's figure is on the host's ----
        {
            sm::ModelConfig c;
            c.pack = fixture("tiny-glimmer.gguf");
            c.devices = {0};
            sg::GlmPlacement pl;
            CHECK(sg::place_config(c, p, p.has_drafter, &pl).empty(), "one card places");
            const uint64_t unit = sg::host_unit(p, pl);
            const sm::Placement all = sg::placement_report(pl, {sg::GlmMemberBytes{}}, unit);
            CHECK(all.host_units == 0 && all.host_units_max == 3 * NL && all.host_unit_bytes > 0, "no unit is on the host unasked");
            c.host_units = 2;
            CHECK(sg::place_config(c, p, p.has_drafter, &pl).empty() && pl.host_ffn == 2, "the config's count is placed");
            const sm::Placement two = sg::placement_report(pl, {sg::GlmMemberBytes{}}, unit);
            CHECK(two.host_units == 2 && two.host_unit_bytes == unit && sg::host_ffn_bytes(p, pl) == 2 * unit,
                  "the report names the count and a matrix's bytes");
            int n = 0;
            for (int64_t il = 0; il < 52; ++il)
                for (int k = 0; k < 3; ++k) n += sg::host_ffn_at(23, 52, il, k);
            CHECK(n == 23, "%d of 23 matrices picked over 52 layers", n);
        }

        // ---- the empty spec: describe()'s total refusal shape ----
        {
            const sm::ModelSpec e = sg::empty_spec();
            CHECK(e.info.family == "glimmer" && e.info.architecture == "muse-glimmer", "the empty spec's identity");
            CHECK(e.info.layers == 0 && e.must.empty() && e.state.empty() && e.scratch == nullptr,
                  "the empty spec declares the shape with zeros");
            CHECK(e.det == sm::DeterminismClass::E1 && e.answer_reserve == 32768,
                  "the empty spec keeps the compiled constants");
        }

        std::printf("glimmer_spec_test: %d checks, %d failed\n", g_checks, g_fail);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return g_fail ? 1 : 0;
}