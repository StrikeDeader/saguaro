// models/nemochonk/tests/vision_seat_test.cpp - host-pictures-141 step 2: the family's vision tower over the
// runtime's seat, on a synthetic mmproj and gpu::fake's cards (the CPU build only).
//
// What this test holds, and what it does not:
//   * the seat adapter (model/nc_vision.hpp's NcTower) opens a synthetic mmproj GGUF, answers the loan and the
//     tokens-per-picture rule the seat's contract asks for, and encodes an IMG1 blob into an SVE1 file the
//     host's reader (runtime/sched's sve1_read) reads back record for record;
//   * the family's describe() declares the vision fact from cfg.mmproj - on when the file is a readable mmproj,
//     off when it is absent or not there (the plan's "off when it is not there");
//   * bind() refuses a mmproj that is not a file, and one whose adapter writes rows a different width than the
//     model's embedding, by name;
//   * the read's splice: prefill with ReadCtx::pictures replaces the pad tokens' embeddings at the picture's
//     positions (the decode after it differs from the same read without pictures), a picture whose rows are the
//     wrong width refuses the read by name, and a picture the prompt does not cover is left alone (the read is
//     the no-picture read).
// What it does not hold: the rows against llama.cpp's mtmd, real pictures, two chats and a saved picture chat -
// the manager's card checks (REPORT names them), and the card path's encode (vision/pixtral.cu), which is the
// family's follow-up (Q9: the CPU backend reads the mmproj from RAM; nothing is resident on a card between
// encodes).
#include "gpu_fake.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_vision.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "saguaro/sched/img1.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace loader = nemochonk::loader;
namespace sched = saguaro::sched;
namespace vis = nemochonk::vision;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                              \
    } while (0)

// ---------------------------------------------------------------- a synthetic mmproj GGUF
// The writer is vision_test.cpp's MmWriter's shape (a minimal GGUF v3: metadata KV + tensor directory +
// 32-byte-aligned tensor data, every value raw little-endian); the geometry is the small one the tower test
// runs (2 layers, hidden 16, 4 heads of 4, FFN 32, patch 2, merge 2, cap 64), with the projection's width a
// parameter - the splice's binds need it to equal the pack's embedding.

namespace {

struct MmTensor {
    std::string name;
    std::vector<uint64_t> shape;   // GGUF order: dim 0 varies fastest
    uint32_t type;                 // 0 = F32, 30 = BF16
    std::vector<uint8_t> bytes;
};

class MmWriter {
    std::vector<uint8_t> kv;
    size_t n_kv = 0;
    std::vector<MmTensor> ts;

    static void app(std::vector<uint8_t>& b, const void* p, size_t n) {
        const uint8_t* q = static_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
    }
    void key(const std::string& k) {
        const uint64_t n = k.size();
        app(kv, &n, 8);
        app(kv, k.data(), k.size());
    }
    void u32(uint32_t v) { app(kv, &v, 4); }
    void u8(uint8_t v) { app(kv, &v, 1); }
    void f32(float v) { app(kv, &v, 4); }

public:
    void kv_u32(const std::string& k, uint32_t v) { key(k); u32(4); u32(v); ++n_kv; }
    void kv_f32(const std::string& k, float v) { key(k); u32(6); f32(v); ++n_kv; }
    void kv_bool(const std::string& k, bool v) { key(k); u32(7); u8(v ? 1 : 0); ++n_kv; }
    void kv_str(const std::string& k, const std::string& v) {
        key(k);
        u32(8);
        const uint64_t n = v.size();
        app(kv, &n, 8);
        app(kv, v.data(), v.size());
        ++n_kv;
    }
    void kv_f32_array(const std::string& k, const std::vector<float>& v) {
        key(k);
        u32(9);
        u32(6);
        const uint64_t n = v.size();
        app(kv, &n, 8);
        for (float x : v) f32(x);
        ++n_kv;
    }
    void tensor(const std::string& name, std::vector<uint64_t> shape, uint32_t type, std::vector<uint8_t> bytes) {
        ts.push_back(MmTensor{std::move(name), std::move(shape), type, std::move(bytes)});
    }
    std::string write(const std::string& path) {
        std::vector<uint8_t> b;
        const uint32_t magic = 0x46554747u;
        const uint32_t version = 3;
        const uint64_t nt = ts.size();
        app(b, &magic, 4);
        app(b, &version, 4);
        app(b, &nt, 8);
        app(b, &n_kv, 8);
        app(b, kv.data(), kv.size());
        uint64_t off = 0;
        for (const MmTensor& t : ts) {
            const uint64_t nl = t.name.size();
            const uint32_t nd = static_cast<uint32_t>(t.shape.size());
            app(b, &nl, 8);
            app(b, t.name.data(), t.name.size());
            app(b, &nd, 4);
            for (uint64_t d : t.shape) app(b, &d, 8);
            app(b, &t.type, 4);
            app(b, &off, 8);
            off += (t.bytes.size() + 31) / 32 * 32;
        }
        b.resize((b.size() + 31) / 32 * 32, 0);
        for (const MmTensor& t : ts) {
            app(b, t.bytes.data(), t.bytes.size());
            b.resize((b.size() + 31) / 32 * 32, 0);
        }
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        std::fwrite(b.data(), 1, b.size(), f);
        std::fclose(f);
        return path;
    }
};

inline std::vector<uint8_t> mm_f32(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// A deterministic fill (the tower test's rng shape, without the rng: a fixed pattern per tensor)
inline std::vector<float> vals(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::sin((float) (i + 1) * seed) * 0.5f;
    return v;
}

/// The synthetic mmproj: the small geometry, the projection's width `n_out`.
inline void build_mmproj(const std::string& path, int n_out) {
    const int n_layer = 2, n_embd = 16, n_ff = 32, n_head = 4, patch = 2, merge = 2, max_side = 64;
    const int64_t patch_in = 3 * patch * patch;
    MmWriter w;
    w.kv_str("general.architecture", "clip");
    w.kv_u32("clip.has_vision_encoder", 1);
    w.kv_u32("clip.vision.embedding_length", n_embd);
    w.kv_u32("clip.vision.feed_forward_length", n_ff);
    w.kv_u32("clip.vision.block_count", n_layer);
    w.kv_u32("clip.vision.attention.head_count", n_head);
    w.kv_u32("clip.vision.patch_size", patch);
    w.kv_u32("nemochonk.vision_encoder.max_image_size", max_side);
    w.kv_u32("clip.vision.spatial_merge_size", merge);
    w.kv_u32("clip.vision.projection_dim", n_out);
    w.kv_u32("nemochonk.vision_encoder.num_channels", 3);
    w.kv_f32("clip.vision.rope.freq_base", 10000.0f);
    w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    w.kv_bool("nemochonk.vision_encoder.add_pre_mm_projector_layer_norm", true);
    w.kv_bool("nemochonk.vision_encoder.adapter_bias", false);
    w.kv_bool("nemochonk.vision_encoder.projector_gelu_tanh_approximate", true);
    const std::vector<float> mean = {0.48145466f, 0.4578275f, 0.40821073f};
    const std::vector<float> stdv = {0.26862954f, 0.26130258f, 0.27577711f};
    w.kv_f32_array("clip.vision.image_mean", mean);
    w.kv_f32_array("clip.vision.image_std", stdv);

    w.tensor("vision_encoder.patch_conv.weight", {(uint64_t) patch_in, (uint64_t) n_embd}, 0,
             mm_f32(vals((size_t) n_embd * patch_in, 1.0f)));
    w.tensor("vision_encoder.ln_pre.weight", {(uint64_t) n_embd}, 0, mm_f32(vals(n_embd, 2.0f)));
    for (int i = 0; i < n_layer; ++i) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        const float s = 3.0f + (float) i;
        w.tensor(p + "attention_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(vals(n_embd, s)));
        w.tensor(p + "ffn_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(vals(n_embd, s + 0.5f)));
        const std::vector<float> wq = vals((size_t) n_embd * n_embd, s + 1.0f);
        w.tensor(p + "attention.wq.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wq));
        w.tensor(p + "attention.wk.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wq));
        w.tensor(p + "attention.wv.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wq));
        w.tensor(p + "attention.wo.weight", {(uint64_t) n_embd, (uint64_t) n_embd}, 0, mm_f32(wq));
        const std::vector<float> w1 = vals((size_t) n_embd * n_ff, s + 2.0f);
        w.tensor(p + "feed_forward.w1.weight", {(uint64_t) n_embd, (uint64_t) n_ff}, 0, mm_f32(w1));
        w.tensor(p + "feed_forward.w3.weight", {(uint64_t) n_embd, (uint64_t) n_ff}, 0, mm_f32(w1));
        w.tensor(p + "feed_forward.w2.weight", {(uint64_t) n_ff, (uint64_t) n_embd}, 0,
                 mm_f32(vals((size_t) n_embd * n_ff, s + 3.0f)));
    }
    w.tensor("pre_mm_projector_norm.weight", {(uint64_t) n_embd}, 0, mm_f32(vals(n_embd, 9.0f)));
    w.tensor("patch_merger.merging_layer.weight", {(uint64_t) (n_embd * merge * merge), (uint64_t) n_embd}, 0,
             mm_f32(vals((size_t) n_embd * merge * merge * n_embd, 10.0f)));
    w.tensor("vision_language_adapter.w_in.weight", {(uint64_t) n_embd, (uint64_t) n_out}, 0,
             mm_f32(vals((size_t) n_out * n_embd, 11.0f)));
    w.tensor("vision_language_adapter.w_out.weight", {(uint64_t) n_out, (uint64_t) n_out}, 0,
             mm_f32(vals((size_t) n_out * n_out, 12.0f)));
    w.write(path);
}

/// An IMG1 blob (serve/img1.py's format): magic, count, then per picture the start, the sides and the RGB888
/// pixels (a deterministic pattern - the tower reads them, the test only checks the rows' shape).
inline void write_img1(const std::string& path,
                       const std::vector<std::tuple<int64_t, int32_t, int32_t>>& pics) {
    std::vector<uint8_t> b;
    const int32_t magic = 0x31474d49;   // "IMG1"
    const int32_t count = (int32_t) pics.size();
    auto app = [&](const void* p, size_t n) {
        const uint8_t* q = static_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
    };
    app(&magic, 4);
    app(&count, 4);
    for (const auto& [start, w, h] : pics) {
        app(&start, 8);
        app(&w, 4);
        app(&h, 4);
        std::vector<uint8_t> px((size_t) w * h * 3);
        for (size_t i = 0; i < px.size(); ++i) px[i] = (uint8_t) ((i * 7 + 13) % 256);
        app(px.data(), px.size());
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
}

}  // namespace

// ---------------------------------------------------------------- the model's harness (model_place_fake_test's)

static sm::Status step(NcModel& m, const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                       std::vector<float>& lg) {
    const int V = (int) m.geo().V;
    lg.assign(rows.size() * (size_t) width * V, 0.0f);
    sm::HandleSet hs;
    sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
               sm::StepShape{(int) rows.size(), width}, sm::ScratchView{}, hs};
    sm::StepOut out;
    out.logits.rows = lg.data();
    out.logits.n_rows = (int) rows.size();
    out.logits.width = width;
    out.logits.vocab = V;
    return m.decode(s, out);
}

static sm::SeqView at(const PartArena& a, uint64_t id, int64_t pos) {
    sm::SeqView v;
    v.conv = id;
    v.pos = pos;
    v.kv = a.kv();
    return v;
}

int main() {
    try {
        maya::gpu::fake::configure({});   // the machine: one card, its host memory
        // ---- 1. the seat adapter's facts and its encode, over a synthetic mmproj
        const std::string mm = "nemochonk-mmproj-seat-synth.gguf";
        build_mmproj(mm, 8);
        NcTower t(mm);
        CHECK(t.peak_bytes() == vis::room_for(t.geo(), 64, 64) && t.peak_bytes() > 0,
              "the loan is the family's own figure at the tower's maximum input (%llu)",
              (unsigned long long) t.peak_bytes());
        CHECK(t.tokens_per_picture() == 256, "the tokens-per-picture rule is (max_side / factor)^2 (%d)",
              t.tokens_per_picture());
        CHECK(!t.on_gpu(), "the CPU backend answers on_gpu false");

        const std::string blob = "nemochonk-img1-seat-synth.bin";
        write_img1(blob, {{3, 8, 8}, {40, 12, 8}});
        const std::string sve1 = "nemochonk-sve1-seat-synth.bin";
        std::string err;
        CHECK(t.encode(blob, sve1, err), "encode: %s", err.c_str());
        std::vector<sched::Sve1Record> recs;
        CHECK(sched::sve1_read(sve1, recs, err), "the host reads the answer back: %s", err.c_str());
        CHECK(recs.size() == 2, "one record per picture (%zu)", recs.size());
        if (recs.size() == 2) {
            // 8 x 8 and 12 x 8 are already the tower's shape (multiples of factor 4, past the cap): the rows
            // are (h / 4) x (w / 4), n_out wide
            CHECK(recs[0].n_tokens == 4 && recs[0].nx == 2 && recs[0].ny == 2 && recs[0].n_embd == 8,
                  "the first record's grid and width (%d %d %d %d)", recs[0].n_tokens, recs[0].nx, recs[0].ny,
                  recs[0].n_embd);
            CHECK(recs[1].n_tokens == 6 && recs[1].nx == 3 && recs[1].ny == 2 && recs[1].n_embd == 8,
                  "the second record's grid and width (%d %d %d %d)", recs[1].n_tokens, recs[1].nx, recs[1].ny,
                  recs[1].n_embd);
            CHECK(recs[0].rows.size() == (size_t) 4 * 8 && recs[1].rows.size() == (size_t) 6 * 8,
                  "the rows' counts");
            bool finite = true;
            for (float x : recs[0].rows) finite = finite && std::isfinite(x);
            CHECK(finite, "the rows are finite");
        }
        // a blob that is not IMG1 refuses by name, and leaves no file behind
        {
            std::FILE* f = std::fopen(blob.c_str(), "wb");
            std::fwrite("NOPE", 1, 4, f);
            std::fclose(f);
            const std::string bad = "nemochonk-sve1-seat-bad.bin";
            CHECK(!t.encode(blob, bad, err) && !err.empty(), "a non-IMG1 blob refuses: %s", err.c_str());
            std::remove(bad.c_str());
        }

        // ---- 2. mmproj_facts (the spec's describe() reads these without the weights)
        uint64_t peak = 0;
        int tokens = 0;
        CHECK(mmproj_facts(mm, peak, tokens, err) && peak == t.peak_bytes() && tokens == t.tokens_per_picture(),
              "mmproj_facts answers the seat's figures (%llu %d): %s", (unsigned long long) peak, tokens,
              err.c_str());

        // ---- 3. describe(): the vision fact from cfg.mmproj, off when it is not there
        const std::string pack = nemochonk::ref::fixture("tiny-mx.blk.gguf");
        sm::ModelConfig cfg;
        cfg.pack = pack;
        sm::ModelSpec s0 = describe_config(cfg);
        CHECK(!s0.caps.images && !s0.vision, "no mmproj: the vision fact is off");
        cfg.mmproj = mm;
        sm::ModelSpec s1 = describe_config(cfg);
        CHECK(s1.caps.images && s1.vision && s1.vision->peak_bytes == peak &&
                  s1.vision->tokens_per_picture == tokens,
              "the mmproj's name: the vision fact is on with the seat's figures");
        cfg.mmproj = "nemochonk-no-such-mmproj.gguf";
        sm::ModelSpec s2 = describe_config(cfg);
        CHECK(!s2.caps.images && !s2.vision, "a mmproj that is not there: the vision fact is off");

        // ---- 4. bind()'s refusals, by name
        cfg.mmproj = "nemochonk-no-such-mmproj.gguf";
        {
            NcModel m(cfg);
            const sm::Status st = m.bind({});
            CHECK(!st.ok && st.message.find("mmproj") != std::string::npos, "a mmproj that is not a file: %s",
                  st.message.c_str());
        }
        {   // the synthetic mmproj's projection (8) is not the tiny pack's embedding's width
            const int64_t dim = loader::load(pack, "", "", "").geo.dim;
            CHECK(dim != 8, "the tiny pack's embedding is not 8 wide (%ld)", (long) dim);
            cfg.mmproj = mm;
            NcModel m(cfg);
            const sm::Status st = m.bind({});
            CHECK(!st.ok && st.message.find("adapter") != std::string::npos, "the width mismatch: %s",
                  st.message.c_str());
        }

        // ---- 5. the read's splice: the rows replace the pad tokens' embeddings at the picture's positions
        const int64_t dim = loader::load(pack, "", "", "").geo.dim;
        const std::string mmE = "nemochonk-mmproj-seat-synth-E.gguf";
        build_mmproj(mmE, (int) dim);
        cfg.mmproj = mmE;
        NcModel m(cfg);
        const sm::Status sb0 = m.bind({});
        CHECK(sb0.ok, "bind with the mmproj: %s", sb0.message.c_str());
        CHECK(m.tower() != nullptr, "the model carries the tower");
        CHECK(m.tower()->peak_bytes() > 0 && m.tower()->tokens_per_picture() > 0, "the seat's figures");

        const int T = 8;   // the prompt: 8 tokens, the picture covers positions 2..5
        std::vector<int32_t> tok = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<float> rows((size_t) 4 * dim, 0.5f);
        const sm::PictureRows pr{2, 4, (int) dim, rows.data()};

        std::vector<float> lg1, lg2, lg3;
        {
            PartArena a, b;
            a.alloc(m.layout(), 64, m.part_devs());
            b.alloc(m.layout(), 64, m.part_devs());
            sm::ReadCtx ca, cb;
            const std::vector<sm::PictureRows> pics{pr};
            ca.pictures = pics;
            const sm::Status sa = m.prefill(at(a, 1, 0), std::span<const int32_t>(tok.data(), (size_t) T), ca);
            CHECK(sa.ok, "the read with the picture: %s", sa.message.c_str());
            const sm::Status sb = m.prefill(at(b, 1, 0), std::span<const int32_t>(tok.data(), (size_t) T), cb);
            CHECK(sb.ok, "the read without: %s", sb.message.c_str());
            CHECK(step(m, {at(a, 1, T)}, {tok[(size_t) T]}, 1, lg1).ok, "the decode after the picture");
            CHECK(step(m, {at(b, 1, T)}, {tok[(size_t) T]}, 1, lg2).ok, "the decode without");
            CHECK(lg1 != lg2, "the picture's rows reached the read (the decode differs)");
        }
        {   // rows of the wrong width refuse the read by name
            PartArena c;
            c.alloc(m.layout(), 64, m.part_devs());
            const sm::PictureRows bad{2, 4, (int) dim / 2, rows.data()};
            sm::ReadCtx cc;
            const std::vector<sm::PictureRows> pics_bad{bad};
            cc.pictures = pics_bad;
            const sm::Status st = m.prefill(at(c, 1, 0), std::span<const int32_t>(tok.data(), (size_t) T), cc);
            CHECK(!st.ok && st.message.find("wide") != std::string::npos, "the wrong width: %s",
                  st.message.c_str());
        }
        {   // a picture the prompt does not cover is left alone: the read is the no-picture read
            PartArena d;
            d.alloc(m.layout(), 64, m.part_devs());
            const sm::PictureRows past{100, 4, (int) dim, rows.data()};
            sm::ReadCtx cd;
            const std::vector<sm::PictureRows> pics_past{past};
            cd.pictures = pics_past;
            const sm::Status st = m.prefill(at(d, 1, 0), std::span<const int32_t>(tok.data(), (size_t) T), cd);
            CHECK(st.ok, "the read past the picture: %s", st.message.c_str());
            CHECK(step(m, {at(d, 1, T)}, {tok[(size_t) T]}, 1, lg3).ok, "the decode");
            CHECK(lg3 == lg2, "a picture the chunk does not cover leaves the read alone");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_vision_seat_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}