// src/core/mtp_gguf.cpp - see include/saguaro_qfn/core/mtp_gguf.hpp.
#include "saguaro_qfn/core/mtp_gguf.hpp"

#include "saguaro_qfn/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <sstream>
#include <thread>

#ifdef SAGUARO_NATIVE_EXPERTS
#include "ggml.h"
#endif

namespace strata::core {

#ifdef SAGUARO_NATIVE_EXPERTS
namespace {

uint16_t f32_to_f16(float x) {   // round to nearest even (numpy's astype(float16), ggml's conversion)
    return ggml_fp32_to_fp16(x);
}
float f16_to_f32(uint16_t h) { return ggml_fp16_to_fp32(h); }

/// tools/mtp_from_gguf.py's q2_0 for one 64-value block: the scale of the least squared error over 17 fractions of
/// the block's |max| (grid {-1, 0, 1, 2} x d), stored as fp16; codes + 1 in 2 bits, four to a byte.
void q2_0_block(const float* x, uint8_t* out) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[i]));
    float best_err = INFINITY, best_d = 0.0f;
    for (int k = 0; k < 17; ++k) {
        const float f = 0.5f + (float) k * (0.5f / 16.0f);
        const float d = amax * f;
        const float inv = d > 0 ? 1.0f / d : 0.0f;
        float err = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float q = std::min(2.0f, std::max(-1.0f, std::nearbyint(x[i] * inv)));
            const float e = q * d - x[i];
            err += e * e;
        }
        if (err < best_err) { best_err = err; best_d = d; }
    }
    const uint16_t d16 = f32_to_f16(best_d);
    const float d = f16_to_f32(d16);
    const float inv = d > 0 ? 1.0f / d : 0.0f;
    std::memcpy(out, &d16, 2);
    for (int i = 0; i < 16; ++i) {
        uint8_t b = 0;
        for (int j = 0; j < 4; ++j) {
            const int c = (int) (std::min(2.0f, std::max(-1.0f, std::nearbyint(x[i * 4 + j] * inv))) + 1.0f);
            b |= (uint8_t) (c << (2 * j));
        }
        out[2 + i] = b;
    }
}

uint16_t bf16_of(float x) {   // round to nearest even, as the tool's bf16()
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct Src {
    const ::strata::GgufModel* m;
    int b;
    const ::strata::TensorInfo* t(const std::string& name) const { return m->find("blk." + std::to_string(b) + "." + name); }
    const uint8_t* data(const ::strata::TensorInfo* ti) const {
        size_t s = 0;
        m->find(ti->name, &s);
        return m->shard(s).tensor_data(*ti);
    }
};

/// rows [r0, r0 + n) of a 2-D (or a 3-D tensor's slice `e`) tensor as float32, `cols` = ne0
bool rows_f32(const Src& src, const ::strata::TensorInfo* t, int64_t e, int64_t r0, int64_t n, std::vector<float>& out,
              std::string& err) {
    const int64_t cols = (int64_t) t->shape[0];
    const int64_t rows = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
    const size_t rb = ggml_row_size((ggml_type) t->type, cols);
    const uint8_t* base = src.data(t) + (size_t) e * rows * rb;
    out.resize((size_t) (n * cols));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), base + (size_t) r0 * rb, (size_t) (n * cols) * 4);
        return true;
    }
    const auto* tt = ggml_get_type_traits((ggml_type) t->type);
    if (tt == nullptr || tt->to_float == nullptr) { err = "mtp gguf: " + t->name + ": no float conversion for its type"; return false; }
    for (int64_t r = 0; r < n; ++r) tt->to_float(base + (size_t) (r0 + r) * rb, out.data() + (size_t) (r * cols), cols);
    return true;
}

}  // namespace
#endif

bool mtp_rt_from_gguf(const std::string& path, const MtpGgufShape& sh, MtpGgufRt& rt, std::string& err) {
#ifndef SAGUARO_NATIVE_EXPERTS
    (void) path; (void) sh; (void) rt;
    err = "mtp: --mtp <GGUF> needs a build with native experts (ggml)";
    return false;
#else
    try {
        const ::strata::GgufModel m = ::strata::GgufModel::open(path);
        const ::strata::GgufFile& meta = m.meta();
        const ::strata::MetaValue* arch = meta.get("general.architecture");
        const std::string a = arch ? arch->s : std::string();
        const ::strata::MetaValue* blocks = meta.get(a + ".block_count");
        const ::strata::MetaValue* nextn = meta.get(a + ".nextn_predict_layers");
        if (blocks == nullptr || nextn == nullptr || nextn->u == 0) {
            err = "mtp: " + path + " has no NextN (MTP) block (" + a + ".nextn_predict_layers)";
            return false;
        }
        const Src src{&m, (int) (blocks->u - nextn->u)};
        const int64_t H = sh.n_embd, FF = sh.n_ff, NE = sh.n_expert, HC = sh.hc, LR = sh.hc_lr;
        auto need = [&](const std::string& n) -> const ::strata::TensorInfo* {
            const ::strata::TensorInfo* t = src.t(n);
            if (t == nullptr) throw std::runtime_error("blk." + std::to_string(src.b) + "." + n + " is missing");
            return t;
        };
        // ---- the dense part, by the drafter's names (tools/mtp_from_gguf.py's table and layout)
        struct Out { std::string name, kind; int64_t rows, cols; std::vector<float> x; };
        std::vector<Out> outs;
        std::vector<float> f;
        auto whole = [&](const std::string& n) {
            const ::strata::TensorInfo* t = need(n);
            const int64_t rows = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
            if (!rows_f32(src, t, 0, 0, rows, f, err)) throw std::runtime_error(err);
            return std::make_pair(rows, (int64_t) t->shape[0]);
        };
        auto add = [&](const char* name, const char* kind, const std::string& n) {
            const auto rc = whole(n);
            outs.push_back({name, kind, rc.first, rc.second, f});
        };
        {   // eh_proj (rows H, columns [embedding | hidden])
            const auto rc = whole("nextn.eh_proj.weight");
            if (rc.first != H || rc.second != 2 * H) throw std::runtime_error("nextn.eh_proj is not " + std::to_string(H) + " x 2H");
            Out e{"fc_embedding.weight", "q8_0", H, H, {}}, h{"fc_hidden.weight", "q8_0", H, H, {}};
            e.x.resize((size_t) (H * H));
            h.x.resize((size_t) (H * H));
            for (int64_t r = 0; r < H; ++r) {
                std::memcpy(e.x.data() + r * H, f.data() + r * 2 * H, (size_t) H * 4);
                std::memcpy(h.x.data() + r * H, f.data() + r * 2 * H + H, (size_t) H * 4);
            }
            outs.push_back(std::move(e));
            outs.push_back(std::move(h));
        }
        add("pre_fc_norm_embedding.weight", "f32", "nextn.enorm.weight");
        add("pre_fc_norm_hidden.weight", "f32", "nextn.hnorm.weight");
        add("self_attn.q_proj.weight", "q8_0", "attn_q.weight");
        add("self_attn.k_proj.weight", "q8_0", "attn_k.weight");
        add("self_attn.v_proj.weight", "q8_0", "attn_v.weight");
        add("self_attn.o_proj.weight", "q8_0", "attn_output.weight");
        add("self_attn.q_norm.weight", "f32", "attn_q_norm.weight");
        add("self_attn.k_norm.weight", "f32", "attn_k_norm.weight");
        auto hc = [&](const char* pre, const char* kind) {   // hc_<kind>_*: norm, down, up, inject (merged down_inject: down rows then inject rows)
            const std::string k = kind;
            add((std::string(pre) + ".hc_norm.weight").c_str(), "f32", "hc_" + k + "_norm.weight");
            const size_t at_down = outs.size();
            if (src.t("hc_" + k + "_down_inject.weight") != nullptr) {
                const auto rc = whole("hc_" + k + "_down_inject.weight");
                if (rc.first != LR + HC) throw std::runtime_error("hc_" + k + "_down_inject is not hc_lr + hc rows");
                outs.push_back({std::string(pre) + ".input_mix_weight_down.weight", "bf16", LR, rc.second,
                                std::vector<float>(f.begin(), f.begin() + LR * rc.second)});
                outs.push_back({std::string(pre) + ".block_inject_weight.weight", "bf16", HC, rc.second,
                                std::vector<float>(f.begin() + LR * rc.second, f.end())});
            } else {
                add((std::string(pre) + ".input_mix_weight_down.weight").c_str(), "bf16", "hc_" + k + "_down.weight");
                add((std::string(pre) + ".block_inject_weight.weight").c_str(), "bf16", "hc_" + k + "_inject.weight");
            }
            add((std::string(pre) + ".input_mix_weight_up.weight").c_str(), "bf16", "hc_" + k + "_up.weight");
            std::swap(outs[at_down + 1], outs.back());   // the tool's order: down, up, inject
        };
        hc("attn_hyper_connection", "attn");
        hc("mlp_hyper_connection", "ffn");
        add("hyper_connection_mixer.hc_norm.weight", "f32", "nextn.hc_head_norm.weight");
        add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", "nextn.hc_head_down.weight");
        add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", "nextn.hc_head_up.weight");
        add("mlp.gate.weight", "bf16", "ffn_gate_inp.weight");
        add("mlp.shared_expert.gate_proj.weight", "q8_0", "ffn_gate_shexp.weight");
        add("mlp.shared_expert.up_proj.weight", "q8_0", "ffn_up_shexp.weight");
        add("mlp.shared_expert.down_proj.weight", "q8_0", "ffn_down_shexp.weight");
        add("mlp.shared_expert_gate.weight", "bf16", "ffn_gate_inp_shexp.weight");
        if (outs[0].cols != H || outs[4].cols != H) throw std::runtime_error("the block is not " + std::to_string(H) + " wide");
        rt.dense.clear();
        rt.index.clear();
        std::ostringstream txt;
        for (const Out& o : outs) {
            rt.dense.resize((rt.dense.size() + 255) & ~(size_t) 255, 0);
            const size_t off = rt.dense.size();
            size_t bytes = 0;
            if (o.kind == "q8_0") {
                bytes = (size_t) o.rows * ggml_row_size(GGML_TYPE_Q8_0, o.cols);
                rt.dense.resize(off + bytes);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, o.x.data(), rt.dense.data() + off, 0, o.rows, o.cols, nullptr);
            } else if (o.kind == "bf16") {
                bytes = o.x.size() * 2;
                rt.dense.resize(off + bytes);
                for (size_t i = 0; i < o.x.size(); ++i) {
                    const uint16_t v = bf16_of(o.x[i]);
                    std::memcpy(rt.dense.data() + off + 2 * i, &v, 2);
                }
            } else {
                bytes = o.x.size() * 4;
                rt.dense.resize(off + bytes);
                std::memcpy(rt.dense.data() + off, o.x.data(), bytes);
            }
            rt.index.push_back({o.name, o.kind, o.rows, o.cols, (uint64_t) off, (uint64_t) bytes});
            txt << o.name << ' ' << o.kind << ' ' << o.rows << ' ' << o.cols << ' ' << off << ' ' << bytes << '\n';
        }
        rt.dense_txt = txt.str();
        // ---- the routed experts as Q2_0 blobs (codes of the interleaved gate/up rows, the down codes, then the scales)
        const ::strata::TensorInfo* tg = need("ffn_gate_exps.weight");
        const ::strata::TensorInfo* tu = need("ffn_up_exps.weight");
        const ::strata::TensorInfo* td = need("ffn_down_exps.weight");
        if (tg->shape.size() != 3 || (int64_t) tg->shape[0] != H || (int64_t) tg->shape[1] != FF || (int64_t) tg->shape[2] != NE ||
            (int64_t) td->shape[0] != FF || (int64_t) td->shape[1] != H)
            throw std::runtime_error("the block's experts are not " + std::to_string(NE) + " x " + std::to_string(H) + " / " +
                                     std::to_string(FF));
        const size_t gu_row = (size_t) (H / 64) * 18, d_row = (size_t) (FF / 64) * 18;
        const size_t blob = 2 * (size_t) FF * gu_row + (size_t) H * d_row;
        rt.blob_bytes = blob;
        rt.experts.assign((size_t) NE * blob, 0);
        const unsigned nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        std::vector<std::string> errs(nt);
        std::vector<std::thread> pool;
        for (unsigned w = 0; w < nt; ++w)
            pool.emplace_back([&, w] {
                std::vector<float> g, u, d;
                std::vector<uint8_t> gu((size_t) 2 * FF * gu_row), dn((size_t) H * d_row);
                for (int64_t e = w; e < NE; e += nt) {
                    if (!rows_f32(src, tg, e, 0, FF, g, errs[w]) || !rows_f32(src, tu, e, 0, FF, u, errs[w]) ||
                        !rows_f32(src, td, e, 0, H, d, errs[w]))
                        return;
                    // the tool's interleave: gate row r at slot 2r, up row r at 2r + 1
                    for (int64_t r = 0; r < FF; ++r)
                        for (int64_t c = 0; c < H / 64; ++c) {
                            q2_0_block(g.data() + r * H + c * 64, gu.data() + (size_t) (2 * r) * gu_row + c * 18);
                            q2_0_block(u.data() + r * H + c * 64, gu.data() + (size_t) (2 * r + 1) * gu_row + c * 18);
                        }
                    for (int64_t r = 0; r < H; ++r)
                        for (int64_t c = 0; c < FF / 64; ++c) q2_0_block(d.data() + r * FF + c * 64, dn.data() + (size_t) r * d_row + c * 18);
                    // codes (gate/up, down), then scales (gate/up, down)
                    uint8_t* o = rt.experts.data() + (size_t) e * blob;
                    for (size_t r = 0; r < (size_t) 2 * FF; ++r)
                        for (int64_t c = 0; c < H / 64; ++c) { std::memcpy(o, gu.data() + r * gu_row + c * 18 + 2, 16); o += 16; }
                    for (size_t r = 0; r < (size_t) H; ++r)
                        for (int64_t c = 0; c < FF / 64; ++c) { std::memcpy(o, dn.data() + r * d_row + c * 18 + 2, 16); o += 16; }
                    for (size_t r = 0; r < (size_t) 2 * FF; ++r)
                        for (int64_t c = 0; c < H / 64; ++c) { std::memcpy(o, gu.data() + r * gu_row + c * 18, 2); o += 2; }
                    for (size_t r = 0; r < (size_t) H; ++r)
                        for (int64_t c = 0; c < FF / 64; ++c) { std::memcpy(o, dn.data() + r * d_row + c * 18, 2); o += 2; }
                }
            });
        for (auto& t : pool) t.join();
        for (const auto& e : errs) if (!e.empty()) { err = e; return false; }
        rt.block = src.b;
        return true;
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + path + ": " + e.what();
        return false;
    }
#endif
}

}  // namespace strata::core
