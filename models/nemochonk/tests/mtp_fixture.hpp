// models/nemochonk/tests/mtp_fixture.hpp - the shared fixture helpers for the MTP head's tests: the tiny
// model's blk.7 bundled into a mtp::Weights (the nextn / DSA / indexer / norm / MoE / head weights), the
// Shapes from the model's metadata, and the MoE LayerParams.  Both mtp_parity_test (the goldens) and
// mtp_chain_test (the chain / rollback / draft head) read it, so the two agree on how the block is built.
#pragma once

#include "nemochonk/mtp/mtp.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <string>
#include <vector>

namespace nemochonk::mtp::test {

using nemochonk::ref::Model;

// every weight pointer mtp_step reads, kept alive by the owner vectors below (the raw pointers into them)
struct AllWeights {
    Weights w;
    std::vector<float> enorm, hnorm, shn, anorm, fnorm, pnorm, qnw, qnb, knw, knb, bias, rnorm;
};

// blk.7 is the MTP block: DSA + MoE, the nextn norms and eh_proj, and the shared head (output.weight)
inline void bundle_all(const Model& m, const nemochonk::moe::LayerParams& mp, AllWeights& a) {
    using nemochonk::moe::type_supported;
    Weights& w = a.w;
    const std::string pre = "blk.7.";
    a.enorm = m.f32(pre + "nextn.enorm.weight");
    a.hnorm = m.f32(pre + "nextn.hnorm.weight");
    a.shn = m.f32(pre + "nextn.shared_head_norm.weight");
    a.anorm = m.f32(pre + "attn_norm.weight");
    a.fnorm = m.f32(pre + "ffn_norm.weight");
    a.pnorm = m.f32(pre + "ffn_pre_exp_norm.weight");
    a.qnw = m.f32(pre + "indexer.q_norm.weight");
    a.qnb = m.f32(pre + "indexer.q_norm.bias");
    a.knw = m.f32(pre + "indexer.k_norm.weight");
    a.knb = m.f32(pre + "indexer.k_norm.bias");
    w.enorm_w = a.enorm.data();
    w.hnorm_w = a.hnorm.data();
    w.shared_head_norm_w = a.shn.data();
    w.attn_norm_w = a.anorm.data();
    w.ffn_norm_w = a.fnorm.data();
    w.pre_exp_norm_w = a.pnorm.data();
    w.q_norm_w = a.qnw.data();
    w.q_norm_b = a.qnb.data();
    w.k_norm_w = a.knw.data();
    w.k_norm_b = a.knb.data();

    auto set2 = [&](const char* n, uint32_t& t, const uint8_t*& p) {
        const std::string full = pre + n;
        t = m.type(full);
        if (!type_supported(t)) throw std::runtime_error(full + ": unsupported ggml type " + std::to_string(t));
        p = m.raw(full);
    };
    set2("nextn.eh_proj.weight", w.t_eh_proj, w.eh_proj_w);
    set2("attn_q.weight", w.t_q, w.q_w);
    set2("attn_k.weight", w.t_k, w.k_w);
    set2("attn_v.weight", w.t_v, w.v_w);
    set2("attn_output.weight", w.t_o, w.o_w);
    set2("indexer.attn_q_b.weight", w.t_iq, w.iq_w);
    set2("indexer.attn_k.weight", w.t_ik, w.ik_w);
    set2("indexer.proj.weight", w.t_iw, w.iw_w);

    w.moe.p = mp;
    set2("ffn_gate_inp.weight", w.moe.t_gate, w.moe.gate);
    set2("ffn_latent_down.weight", w.moe.t_lat_down, w.moe.lat_down);
    set2("ffn_latent_up.weight", w.moe.t_lat_up, w.moe.lat_up);
    set2("ffn_up_shexp.weight", w.moe.t_sh_up, w.moe.sh_up);
    set2("ffn_down_shexp.weight", w.moe.t_sh_down, w.moe.sh_down);
    set2("ffn_up_exps.weight", w.moe.t_up, w.moe.up);
    set2("ffn_down_exps.weight", w.moe.t_down, w.moe.down);
    a.bias = m.f32(pre + "exp_probs_b.bias");
    a.rnorm = m.f32(pre + "ffn_routed_norm.weight");
    w.moe.bias = a.bias.data();
    w.moe.routed_norm = a.rnorm.data();

    w.t_head = m.type("output.weight");
    if (!type_supported(w.t_head)) throw std::runtime_error("output.weight: unsupported ggml type");
    w.head_w = m.raw("output.weight");
    w.vocab = (int64_t) m.u("nemochonk.vocab_size");
}

// the MoE layer's geometry from the model's metadata (blk.7's experts' inner size included)
inline nemochonk::moe::LayerParams tiny_moe_params(const Model& m) {
    nemochonk::moe::LayerParams p;
    p.dim = (uint32_t) m.u("nemochonk.embedding_length");
    p.experts = (uint32_t) m.u("nemochonk.expert_count");
    p.top_k = (uint32_t) m.u("nemochonk.expert_used_count");
    p.latent = (uint32_t) m.u("nemochonk.moe_latent_size");
    p.routed_scale = (float) m.f("nemochonk.expert_weights_scale");
    p.renorm = m.u("nemochonk.expert_weights_norm") != 0;
    p.eps = (float) m.f("nemochonk.attention.layer_norm_rms_epsilon");
    p.clamp = 16.0f;
    const auto& md = m.gguf().metadata();
    const auto it = md.find("nemochonk.router_bias_space");
    p.bias_in_score_space = it != md.end() && it->second.s == "score";
    maya::MetaValue v;
    if (m.gguf().get_full("nemochonk.expert_feed_forward_length", v) && v.items.size() > 7)
        p.ffn = (uint32_t) v.items.at(7).u;
    return p;
}

// the MTP layer's geometry from the model's metadata
inline Shapes tiny_shapes(const Model& m) {
    Shapes s;
    s.dim = (int64_t) m.u("nemochonk.embedding_length");
    s.heads = (int64_t) m.u("nemochonk.attention.head_count");
    s.head_dim = (int64_t) m.u("nemochonk.attention.key_length");
    s.indexer.heads = (int) m.u("nemochonk.attention.indexer.head_count");
    s.indexer.dim = (int) m.u("nemochonk.attention.indexer.key_length");
    s.indexer.topk = (int) m.u("nemochonk.attention.indexer.top_k");
    s.indexer.eps = (float) m.f("nemochonk.attention.layer_norm_epsilon");
    s.depth = 3;
    s.eps = (float) m.f("nemochonk.attention.layer_norm_rms_epsilon");
    s.dsa_eps = s.indexer.eps;
    return s;
}

}  // namespace nemochonk::mtp::test