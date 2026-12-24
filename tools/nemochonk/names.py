"""The two NemoChonk tensor name maps.

blk: llama.cpp's names (blk.N.*, 40 trunk blocks + the MTP block), from llama-arch.cpp / load_arch_tensors at 3ea58b12.
orig: the release's safetensors names (layers.S.* over its 72 sublayers, mtp_layers.0.*, mtp_*), from llama.cpp's
gguf-py tensor_mapping (the NEMOCHONK block map + the Mistral rows) and conversion/nemochonk.py.

A block's tensors sit on its mixer sublayer (the norm, the connection and the mixer) or its FFN sublayer (the rest).
The converter maps either sublayer to the block, so a loader should map by block, not by sublayer.
"""
from __future__ import annotations

import dataclasses
import re

from .geometry import Geometry


@dataclasses.dataclass(frozen=True)
class Spec:
    kind: str             # blk name with the block number taken out, e.g. "attn_q.weight"
    block: int            # -1 for the globals
    shape: tuple          # GGUF order (ne0 first), as llama.cpp's create_tensor
    f32: bool             # kept F32 in the release layout (converter rule)
    expert: bool = False

    @property
    def blk(self) -> str:
        return self.kind if self.block < 0 else f"blk.{self.block}.{self.kind}"


# kind -> (release name below layers.S. / mtp_layers.0., sublayer: "m" mixer or "f" ffn)
_ORIG = {
    "attn_norm.weight": ("attention_norm.weight", "m"),
    "hc_attn_read.weight": ("attention_connection.reader.read_logit", "m"),
    "hc_attn_write.weight": ("attention_connection.writer.write_logit", "m"),
    "hc_attn_mix.weight": ("attention_connection.writer.discount.retention_logit", "m"),
    "attn_q.weight": ("attention.wq.weight", "m"),
    "attn_k.weight": ("attention.wk.weight", "m"),
    "attn_v.weight": ("attention.wv.weight", "m"),
    "attn_output.weight": ("attention.wo.weight", "m"),
    "attn_gate.weight": ("attention.wo_gate.weight", "m"),
    "ssm_conv1d.weight": ("attention.conv1d.weight", "m"),
    "ssm_alpha.weight": ("attention.w_decay.weight", "m"),
    "ssm_beta.weight": ("attention.w_beta.weight", "m"),
    "ssm_a.weight": ("attention.decay.A_log", "m"),
    "ssm_dt.bias": ("attention.decay.dt_bias", "m"),
    "ssm_norm.weight": ("attention.o_norm.weight", "m"),
    "indexer.q_norm.weight": ("attention.indexer.q_input_norm.weight", "m"),
    "indexer.q_norm.bias": ("attention.indexer.q_input_norm.bias", "m"),
    "indexer.k_norm.weight": ("attention.indexer.k_norm.weight", "m"),
    "indexer.k_norm.bias": ("attention.indexer.k_norm.bias", "m"),
    "indexer.attn_q_b.weight": ("attention.indexer.wq_b.weight", "m"),
    "indexer.attn_k.weight": ("attention.indexer.wk.weight", "m"),
    "indexer.proj.weight": ("attention.indexer.weights_proj.weight", "m"),
    "ffn_norm.weight": ("ffn_norm.weight", "f"),
    "hc_ffn_read.weight": ("ffn_connection.reader.read_logit", "f"),
    "hc_ffn_write.weight": ("ffn_connection.writer.write_logit", "f"),
    "hc_ffn_mix.weight": ("ffn_connection.writer.discount.retention_logit", "f"),
    "ffn_up.weight": ("ffn.ffn.w1.weight", "f"),
    "ffn_down.weight": ("ffn.ffn.w2.weight", "f"),
    "hc_moe_read.weight": ("shortcut_moe_reader.read_logit", "f"),
    "ffn_pre_exp_norm.weight": ("shortcut_moe_pre_norm.weight", "f"),
    "ffn_gate_inp.weight": ("gate.weight", "f"),
    "exp_probs_b.bias": ("router_biases", "f"),
    "ffn_latent_down.weight": ("routed_expert_down_proj.weight", "f"),
    "ffn_latent_up.weight": ("routed_expert_up_proj.weight", "f"),
    "ffn_routed_norm.weight": ("routed_expert_norm.weight", "f"),
    "ffn_up_exps.weight": ("experts.w1.weight", "f"),
    "ffn_down_exps.weight": ("experts.w2.weight", "f"),
    "ffn_up_shexp.weight": ("shared_experts.w1.weight", "f"),
    "ffn_down_shexp.weight": ("shared_experts.w2.weight", "f"),
}
_ORIG_MTP = {
    "nextn.eh_proj.weight": "mtp_linear.weight",
    "nextn.enorm.weight": "mtp_norm_e.weight",
    "nextn.hnorm.weight": "mtp_norm_h.weight",
    "nextn.shared_head_norm.weight": "mtp_norm.weight",
}
_ORIG_GLOBAL = {
    "token_embd.weight": "tok_embeddings.weight",
    "output_norm.weight": "norm.weight",
    "output.weight": "output.weight",
    "hc_head_read.weight": "wide_residual_readout.read_logit",
}
# converter rule (conversion/base.py _tensor_requires_f32 + nemochonk's retention force): F32 in the release layout
_F32_KINDS = {"ffn_gate_inp.weight", "ssm_conv1d.weight", "indexer.proj.weight", "hc_attn_mix.weight",
              "hc_ffn_mix.weight"}


def specs(geo: Geometry) -> list:
    p = geo.params
    E, V, S = p["dim"], p["vocab_size"], geo.n_stream
    hd, nh, nkv = p["head_dim"], p["n_heads"], p["n_kv_heads"]
    h, d, v, r, k = geo.gdp_h, geo.gdp_d, geo.gdp_h * geo.gdp_v, geo.gdp_r, geo.gdp_conv
    dsa, moe = p["dsa"], p["moe"]
    ih, idim = dsa["n_heads"], dsa["head_dim"]
    lat, fexp, ne = moe["expert_latent_dim"], moe["expert_hidden_dim"], moe["num_experts"]
    out = []

    def add(kind, block, shape, expert=False):
        f32 = len(shape) == 1 or kind.endswith("_norm.weight") or kind in _F32_KINDS or \
            not kind.endswith(".weight")
        out.append(Spec(kind, block, tuple(int(x) for x in shape), f32, expert))

    add("token_embd.weight", -1, (E, V))
    add("output.weight", -1, (E, V))
    if geo.n_trunk:
        add("output_norm.weight", -1, (E,))
        add("hc_head_read.weight", -1, (S,))
    for b in geo.blocks:
        i = b.index
        add("attn_norm.weight", i, (E,))
        if b.mtp:
            add("nextn.eh_proj.weight", i, (2 * E, E))
            add("nextn.enorm.weight", i, (E,))
            add("nextn.hnorm.weight", i, (E,))
            add("nextn.shared_head_norm.weight", i, (E,))
        else:
            add("hc_attn_read.weight", i, (S,))
            add("hc_attn_write.weight", i, (S,))
            add("hc_attn_mix.weight", i, (S, S))
        if b.mixer == "gdp":
            add("attn_q.weight", i, (E, h * d))
            add("attn_k.weight", i, (E, h * d * r))
            add("attn_v.weight", i, (E, v * r))
            add("attn_output.weight", i, (v, E))
            add("attn_gate.weight", i, (E, v))
            add("ssm_conv1d.weight", i, (k, h * d + r * (h * d + v)))
            add("ssm_alpha.weight", i, (E, h))
            add("ssm_beta.weight", i, (E, h * r))
            add("ssm_a.weight", i, (h,))
            add("ssm_dt.bias", i, (h,))
            add("ssm_norm.weight", i, (v,))
        else:
            add("attn_q.weight", i, (E, hd * nh))
            add("attn_k.weight", i, (E, hd * nkv))
            add("attn_v.weight", i, (E, hd * nkv))
            add("attn_output.weight", i, (hd * nh, E))
            add("indexer.q_norm.weight", i, (E,))
            add("indexer.q_norm.bias", i, (E,))
            add("indexer.k_norm.weight", i, (idim,))
            add("indexer.k_norm.bias", i, (idim,))
            add("indexer.attn_q_b.weight", i, (E, idim * ih))
            add("indexer.attn_k.weight", i, (E, idim))
            add("indexer.proj.weight", i, (E, ih))
        if b.ffn == "none":
            continue
        add("ffn_norm.weight", i, (E,))
        if not b.mtp:
            add("hc_ffn_read.weight", i, (S,))
            add("hc_ffn_write.weight", i, (S,))
            add("hc_ffn_mix.weight", i, (S, S))
        if b.ffn == "dense":
            add("ffn_up.weight", i, (E, p["hidden_dim"]))
            add("ffn_down.weight", i, (p["hidden_dim"], E))
        else:
            if not b.mtp:
                add("hc_moe_read.weight", i, (S,))
            add("ffn_pre_exp_norm.weight", i, (E,))
            add("ffn_gate_inp.weight", i, (E, ne))
            add("exp_probs_b.bias", i, (ne,))
            add("ffn_latent_down.weight", i, (E, lat))
            add("ffn_latent_up.weight", i, (lat, E))
            add("ffn_routed_norm.weight", i, (lat,))
            add("ffn_up_exps.weight", i, (lat, fexp, ne), expert=True)
            add("ffn_down_exps.weight", i, (fexp, lat, ne), expert=True)
            add("ffn_up_shexp.weight", i, (E, fexp))
            add("ffn_down_shexp.weight", i, (fexp, E))
    return out


def orig_name(geo: Geometry, s: Spec) -> str:
    if s.block < 0:
        return _ORIG_GLOBAL[s.kind]
    b = geo.blocks[s.block]
    if b.mtp:
        return _ORIG_MTP.get(s.kind) or "mtp_layers.0." + _ORIG[s.kind][0]
    rest, where = _ORIG[s.kind]
    sub = b.sublayers[0] if where == "m" or len(b.sublayers) == 1 else b.sublayers[1]
    return f"layers.{sub}.{rest}"


def blk_from_orig(geo: Geometry, name: str) -> str:
    """Release name -> llama.cpp name (the inverse of orig_name; sublayer -> block as the converter does)."""
    for k, v in _ORIG_GLOBAL.items():
        if name == v:
            return k
    for k, v in _ORIG_MTP.items():
        if name == v:
            return f"blk.{len(geo.blocks) - 1}.{k}"
    rev = {v[0]: k for k, v in _ORIG.items()}
    if name.startswith("mtp_layers.0."):
        return f"blk.{len(geo.blocks) - 1}.{rev[name[len('mtp_layers.0.'):]]}"
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if not m:
        raise KeyError(name)
    sub = int(m.group(1))
    block = next(b.index for b in geo.blocks if sub in b.sublayers)
    return f"blk.{block}.{rev[m.group(2)]}"
