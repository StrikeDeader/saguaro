// models/nemochonk/vision/mmproj.hpp - reading the published mmproj GGUF: the tower's geometry and its weights.
//
// The mmproj is a separate file the model's setup downloads beside the trunk (PLAN-nemochonk section 3: "Vision
// (Pixtral, 30 layers) 1.67 B, 3.34 GB BF16, separate mmproj GGUF"; section 7's N1.7 lists ggml-org's mmproj as one
// of setup's published primaries).  It is a CLIP file: general.architecture "clip", the vision encoder's geometry
// under clip.vision.*, and the tower's tensors under vision_encoder.* / patch_merger.* / vision_language_adapter.*.
// This header reads it with the tree's own GGUF reader (saguaro/artifact/gguf_reader.hpp - the one the family's loader
// uses, mmap, no ggml dependency) and fills pixtral.hpp's Weights.
//
// WHAT IS READ AS PUBLISHED, NOTHING RE-QUANTISED.  Only the two types the file carries are accepted: F32 and
// BF16.  A quantised tensor (Q8_0 and the rest) is refused by name - the family's rule for a published file is to
// read it as published or refuse it loudly (N0.7's IQ2_M deferral is the precedent), never to requantise it.
//
// THE KEY LIST.  Every key is tried in the order below, first hit wins; the alternatives are the two naming
// schemes a Mistral mmproj can carry (llama.cpp's clip.* keys, and the release's own nemochonk.vision_encoder.*
// names), the same two-scheme rule N0.2's loader follows for the trunk (Ken Q8).  `clip.vision.projector.scale_factor`
// is added as a third spelling of the merge - the tree's own tools/vision/inkling2v_patch.py records it as the key
// another converter writes for the same fact.
//
// WHAT IS NOT READ HERE.  The vocabulary and the image / break / end token ids belong to the server's template
// (N1.5, families/mistral5.py); they are carried in Geo only so a caller that places the rows itself can check them.
// The sidecar expert index and the trunk's two name maps are N0.2's, not this file's.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"
#include "nemochonk/vision/pixtral.hpp"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk::vision {

namespace mmproj_detail {

/// A tensor the tower can read: F32 as it is, BF16 widened on the fly.  Anything else is refused by name.
inline bool type_ok(uint32_t t) { return t == 0 || t == 30; }

inline float bf16_to_f32(uint16_t u) {
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, 4);
    return v;
}

/// A 1-D tensor widened to f32 (the norms and the biases: thousands of values, not millions).
inline std::vector<float> widen(const maya::TensorInfo& t, const uint8_t* base) {
    const uint64_t n = t.elements();
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    if (t.type == 0) {
        const float* src = reinterpret_cast<const float*>(base);
        for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = src[i];
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base);
        for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(src[i]);
    }
    return out;
}

inline Mat as_mat(const maya::TensorInfo& t, const uint8_t* base, int64_t out_dim, int64_t in_dim,
                  const std::string& what) {
    if (!type_ok(t.type)) {
        throw std::runtime_error("mmproj: " + what + " has type " + t.type_name() + ", expected F32 or BF16");
    }
    if (t.shape.size() != 2 || t.shape[0] != static_cast<uint64_t>(in_dim) ||
        t.shape[1] != static_cast<uint64_t>(out_dim)) {
        throw std::runtime_error("mmproj: " + what + " has shape [" + std::to_string(t.shape.size() > 0 ? t.shape[0] : 0) +
                                 (t.shape.size() > 1 ? ", " + std::to_string(t.shape[1]) : "") + "], expected [" +
                                 std::to_string(in_dim) + ", " + std::to_string(out_dim) + "]");
    }
    Mat m;
    m.data = base;
    m.type = t.type == 0 ? WType::F32 : WType::BF16;
    m.out = out_dim;
    m.in = in_dim;
    return m;
}

}  // namespace mmproj_detail

/// The mmproj's geometry, read from a file's metadata.  false + err when the file is not a CLIP vision file or a
/// key it must carry is missing.
inline bool mmproj_geometry(const maya::GgufFile& f, Geo& geo, std::string& err) {
    const maya::MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->s != "clip") {
        err = "mmproj: general.architecture is '" + (arch ? arch->s : std::string("<absent>")) + "', expected 'clip'";
        return false;
    }
    const maya::MetaValue* has_vis = f.get("clip.has_vision_encoder");
    if (has_vis && has_vis->u == 0) {
        err = "mmproj: clip.has_vision_encoder is false - the file carries no vision encoder";
        return false;
    }

    auto u32 = [&](const char* const* keys, size_t n, int& dst) {
        for (size_t i = 0; i < n; ++i) {
            const maya::MetaValue* v = f.get(keys[i]);
            if (v) {
                dst = static_cast<int>(v->u);
                return true;
            }
        }
        return false;
    };
    auto f32 = [&](const char* const* keys, size_t n, float& dst) {
        for (size_t i = 0; i < n; ++i) {
            const maya::MetaValue* v = f.get(keys[i]);
            if (v) {
                dst = static_cast<float>(v->num());
                return true;
            }
        }
        return false;
    };
    auto boolean = [&](const char* const* keys, size_t n, bool& dst) {
        for (size_t i = 0; i < n; ++i) {
            const maya::MetaValue* v = f.get(keys[i]);
            if (v) {
                dst = v->u != 0;
                return true;
            }
        }
        return false;
    };

    static const char* kEmb[] = {"clip.vision.embedding_length", "nemochonk.vision_encoder.hidden_size"};
    static const char* kFf[] = {"clip.vision.feed_forward_length", "nemochonk.vision_encoder.intermediate_size"};
    static const char* kLayers[] = {"clip.vision.block_count", "nemochonk.vision_encoder.num_hidden_layers"};
    static const char* kHeads[] = {"clip.vision.attention.head_count", "nemochonk.vision_encoder.num_attention_heads"};
    static const char* kPatch[] = {"clip.vision.patch_size", "nemochonk.vision_encoder.patch_size"};
    static const char* kMax[] = {"nemochonk.vision_encoder.max_image_size", "clip.vision.image_size"};
    static const char* kMerge[] = {"clip.vision.spatial_merge_size", "clip.vision.projector.scale_factor",
                                   "nemochonk.vision_encoder.spatial_merge_size"};
    static const char* kOut[] = {"clip.vision.projection_dim", "nemochonk.vision_encoder.projection_dim"};
    static const char* kChan[] = {"nemochonk.vision_encoder.num_channels", "clip.vision.number_of_channels"};
    static const char* kTheta[] = {"clip.vision.rope.freq_base", "nemochonk.vision_encoder.rope_theta"};
    static const char* kEps[] = {"clip.vision.attention.layer_norm_epsilon", "nemochonk.vision_encoder.layer_norm_eps"};
    static const char* kPreNorm[] = {"nemochonk.vision_encoder.add_pre_mm_projector_layer_norm"};
    static const char* kBias[] = {"nemochonk.vision_encoder.adapter_bias"};
    static const char* kGelu[] = {"nemochonk.vision_encoder.projector_gelu_tanh_approximate"};

    auto need = [&](const char* const* keys, size_t n, const char* what) {
        for (size_t i = 0; i < n; ++i) {
            if (f.get(keys[i])) return true;
        }
        err = std::string("mmproj: the file carries no ") + what;
        return false;
    };

    if (!need(kEmb, 2, "vision embedding length") || !need(kFf, 2, "vision feed-forward length") ||
        !need(kLayers, 2, "vision block count") || !need(kHeads, 2, "vision attention head count") ||
        !need(kPatch, 2, "vision patch size")) {
        return false;
    }
    u32(kEmb, 2, geo.n_embd);
    u32(kFf, 2, geo.n_ff);
    u32(kLayers, 2, geo.n_layer);
    u32(kHeads, 2, geo.n_head);
    u32(kPatch, 2, geo.patch);
    u32(kMax, 2, geo.max_side);
    u32(kMerge, 3, geo.merge);
    u32(kOut, 2, geo.n_out);
    u32(kChan, 2, geo.n_channels);
    f32(kTheta, 2, geo.rope_theta);
    f32(kEps, 2, geo.eps);
    boolean(kPreNorm, 1, geo.pre_proj_norm);
    boolean(kBias, 1, geo.adapter_bias);
    boolean(kGelu, 1, geo.gelu_tanh);

    static const char* kMean[] = {"clip.vision.image_mean"};
    static const char* kStd[] = {"clip.vision.image_std"};
    if (const maya::MetaValue* v = f.get(kMean[0])) {
        if (v->items.size() == 3) {
            for (int i = 0; i < 3; ++i) geo.mean[i] = static_cast<float>(v->items[static_cast<size_t>(i)].num());
        }
    }
    if (const maya::MetaValue* v = f.get(kStd[0])) {
        if (v->items.size() == 3) {
            for (int i = 0; i < 3; ++i) geo.stdv[i] = static_cast<float>(v->items[static_cast<size_t>(i)].num());
        }
    }

    geo.d_head = geo.n_embd / geo.n_head;
    if (!geo.valid()) {
        err = "mmproj: the geometry is not one the tower runs (layers " + std::to_string(geo.n_layer) + ", hidden " +
              std::to_string(geo.n_embd) + ", heads " + std::to_string(geo.n_head) + ", patch " +
              std::to_string(geo.patch) + ", merge " + std::to_string(geo.merge) + ", cap " +
              std::to_string(geo.max_side) + ", out " + std::to_string(geo.n_out) + ")";
        return false;
    }
    return true;
}

/// The mmproj's weights, checked against the geometry.  The file must outlive the returned Weights (the tensors are
/// pointers into its mapping).  Throws on a missing tensor, a wrong shape, a type the tower does not read, or a
/// patch convolution whose shape is not the 2-D one this library computes (it throws rather than answering false +
/// err: the read is all-or-nothing, and the message names the tensor).
inline Weights mmproj_weights(const maya::GgufFile& f, const Geo& geo) {
    using namespace mmproj_detail;
    Weights w;

    auto find = [&](const std::string& name) -> const maya::TensorInfo* {
        const maya::TensorInfo* t = f.find(name);
        if (!t) throw std::runtime_error("mmproj: missing tensor '" + name + "'");
        return t;
    };
    auto base = [&](const maya::TensorInfo* t) -> const uint8_t* { return f.tensor_data(*t); };

    // the patch convolution: [3 * patch * patch, n_embd], one row per output, the row's entries in
    // (channel, kernel row, kernel column) order - vit_shared.hpp's pack_patches produces exactly that order.
    const maya::TensorInfo* pc = find("vision_encoder.patch_conv.weight");
    const int64_t patch_in = geo.patch_in();
    if (pc->shape.size() == 4) {
        throw std::runtime_error("mmproj: vision_encoder.patch_conv.weight is 4-D [" +
                                 std::to_string(pc->shape[0]) + ", " + std::to_string(pc->shape[1]) + ", " +
                                 std::to_string(pc->shape[2]) + ", " + std::to_string(pc->shape[3]) +
                                 "]; this tower reads the 2-D [3 * patch * patch, n_embd] form (the per-output "
                                 "rows in (channel, kernel row, kernel column) order).  The published file's shape "
                                 "is owed a check before N1.6 lands on a card (REPORT's open question).");
    }
    w.patch_conv = as_mat(*pc, base(pc), geo.n_embd, patch_in, "vision_encoder.patch_conv.weight");

    const maya::TensorInfo* ln = find("vision_encoder.ln_pre.weight");
    if (ln->elements() != static_cast<uint64_t>(geo.n_embd)) {
        throw std::runtime_error("mmproj: vision_encoder.ln_pre.weight has " + std::to_string(ln->elements()) +
                                 " values, expected " + std::to_string(geo.n_embd));
    }
    w.ln_pre = widen(*ln, base(ln));

    w.layers.resize(static_cast<size_t>(geo.n_layer));
    for (int i = 0; i < geo.n_layer; ++i) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        Layer& l = w.layers[static_cast<size_t>(i)];
        const maya::TensorInfo* t = find(p + "attention_norm.weight");
        if (t->elements() != static_cast<uint64_t>(geo.n_embd)) {
            throw std::runtime_error("mmproj: " + p + "attention_norm.weight has " + std::to_string(t->elements()) +
                                     " values, expected " + std::to_string(geo.n_embd));
        }
        l.attn_norm = widen(*t, base(t));
        t = find(p + "ffn_norm.weight");
        if (t->elements() != static_cast<uint64_t>(geo.n_embd)) {
            throw std::runtime_error("mmproj: " + p + "ffn_norm.weight has " + std::to_string(t->elements()) +
                                     " values, expected " + std::to_string(geo.n_embd));
        }
        l.ffn_norm = widen(*t, base(t));
        l.wq = as_mat(*find(p + "attention.wq.weight"), base(find(p + "attention.wq.weight")), geo.n_embd, geo.n_embd,
                      p + "attention.wq.weight");
        l.wk = as_mat(*find(p + "attention.wk.weight"), base(find(p + "attention.wk.weight")), geo.n_embd, geo.n_embd,
                      p + "attention.wk.weight");
        l.wv = as_mat(*find(p + "attention.wv.weight"), base(find(p + "attention.wv.weight")), geo.n_embd, geo.n_embd,
                      p + "attention.wv.weight");
        l.wo = as_mat(*find(p + "attention.wo.weight"), base(find(p + "attention.wo.weight")), geo.n_embd, geo.n_embd,
                      p + "attention.wo.weight");
        l.w1 = as_mat(*find(p + "feed_forward.w1.weight"), base(find(p + "feed_forward.w1.weight")), geo.n_ff,
                      geo.n_embd, p + "feed_forward.w1.weight");
        l.w3 = as_mat(*find(p + "feed_forward.w3.weight"), base(find(p + "feed_forward.w3.weight")), geo.n_ff,
                      geo.n_embd, p + "feed_forward.w3.weight");
        l.w2 = as_mat(*find(p + "feed_forward.w2.weight"), base(find(p + "feed_forward.w2.weight")), geo.n_embd,
                      geo.n_ff, p + "feed_forward.w2.weight");
    }

    const maya::TensorInfo* pn = f.find("pre_mm_projector_norm.weight");
    if (pn) {
        if (pn->elements() != static_cast<uint64_t>(geo.n_embd)) {
            throw std::runtime_error("mmproj: pre_mm_projector_norm.weight has " + std::to_string(pn->elements()) +
                                     " values, expected " + std::to_string(geo.n_embd));
        }
        w.pre_proj = widen(*pn, base(pn));
    } else if (geo.pre_proj_norm) {
        throw std::runtime_error("mmproj: the file asks for a pre-mm-projector norm but carries no "
                                 "pre_mm_projector_norm.weight");
    }

    if (geo.merge > 1) {
        const maya::TensorInfo* m = find("patch_merger.merging_layer.weight");
        w.merger = as_mat(*m, base(m), geo.n_embd, geo.n_embd * geo.merge * geo.merge,
                          "patch_merger.merging_layer.weight");
    }

    const maya::TensorInfo* ai = find("vision_language_adapter.w_in.weight");
    w.adapter_in = as_mat(*ai, base(ai), geo.n_out, geo.n_embd, "vision_language_adapter.w_in.weight");
    const maya::TensorInfo* ao = find("vision_language_adapter.w_out.weight");
    w.adapter_out = as_mat(*ao, base(ao), geo.n_out, geo.n_out, "vision_language_adapter.w_out.weight");
    if (const maya::TensorInfo* b = f.find("vision_language_adapter.w_in.bias")) {
        // the element count is checked like every norm's: matmul (and the device adapter's gemv) reads bias[o] for
        // o < n_out, so a short bias is an OOB read, not a surprise
        if (b->elements() != static_cast<uint64_t>(geo.n_out)) {
            throw std::runtime_error("mmproj: vision_language_adapter.w_in.bias has " +
                                     std::to_string(b->elements()) + " values, expected " +
                                     std::to_string(geo.n_out));
        }
        w.adapter_b_in = widen(*b, base(b));
    }
    if (const maya::TensorInfo* b = f.find("vision_language_adapter.w_out.bias")) {
        if (b->elements() != static_cast<uint64_t>(geo.n_out)) {
            throw std::runtime_error("mmproj: vision_language_adapter.w_out.bias has " +
                                     std::to_string(b->elements()) + " values, expected " +
                                     std::to_string(geo.n_out));
        }
        w.adapter_b_out = widen(*b, base(b));
    }
    if (geo.adapter_bias && (w.adapter_b_in.empty() || w.adapter_b_out.empty())) {
        throw std::runtime_error("mmproj: the file asks for adapter biases but carries no w_in.bias / w_out.bias");
    }
    return w;
}

/// The whole read: the file, its geometry and its weights.  The returned holder keeps the mapping alive - hand its
/// .geo / .weights to a Tower and keep the holder until the tower dies.
struct Mmproj {
    std::unique_ptr<maya::GgufFile> file;
    Geo geo;
    Weights weights;
    std::string path;
};

inline Mmproj mmproj_open(const std::string& path) {
    Mmproj m;
    m.path = path;
    m.file = std::make_unique<maya::GgufFile>(path);
    std::string err;
    if (!mmproj_geometry(*m.file, m.geo, err)) throw std::runtime_error(err);
    m.weights = mmproj_weights(*m.file, m.geo);
    return m;
}

}  // namespace nemochonk::vision