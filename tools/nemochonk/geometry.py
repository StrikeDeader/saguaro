"""NemoChonk geometry: params.json -> blocks and the hparams llama.cpp's GGUF carries (conversion/nemochonk.py at
3ea58b12), plus the tiny configuration the fixtures use."""
from __future__ import annotations

import copy
import dataclasses
import json
import re


@dataclasses.dataclass(frozen=True)
class Block:
    index: int            # llama.cpp block id (blk.N)
    mixer: str            # "gdp" | "dsa"
    ffn: str              # "none" | "dense" | "moe"
    sublayers: tuple      # the release's layers.N indices this block covers (the MTP block: ())
    mtp: bool = False


@dataclasses.dataclass
class Geometry:
    params: dict
    blocks: list

    @property
    def n_trunk(self) -> int:
        return sum(1 for b in self.blocks if not b.mtp)

    @property
    def has_mtp(self) -> bool:
        return any(b.mtp for b in self.blocks)

    def __getattr__(self, k):
        p = self.__dict__.get("params")
        if p is not None and k in p:
            return p[k]
        raise AttributeError(k)

    # derived sizes
    @property
    def gdp_h(self): return self.params["gdp"]["n_qk_heads"]
    @property
    def gdp_d(self): return self.params["gdp"]["qk_head_dim"]
    @property
    def gdp_v(self): return self.params["gdp"]["v_head_dim"]
    @property
    def gdp_r(self): return self.params["gdp"]["num_householder"]
    @property
    def gdp_conv(self): return self.params["gdp"]["conv_kernel_size"]
    @property
    def gdp_channels(self): return self.gdp_h * (self.gdp_d + self.gdp_r * (self.gdp_d + self.gdp_v))
    @property
    def n_stream(self): return self.params["residual"]["wide_residual"]["num_residuals"]
    @property
    def moe(self): return self.params["moe"]
    @property
    def dsa(self): return self.params["dsa"]


def parse_pattern(pattern: str, with_mtp: bool) -> list:
    parts = re.findall(r"[M*][-E]?", pattern)
    if "".join(parts) != pattern:
        raise ValueError(f"invalid NemoChonk layer pattern {pattern!r}")
    blocks, sub = [], 0
    for i, p in enumerate(parts):
        blocks.append(Block(i, "gdp" if p[0] == "M" else "dsa",
                            {"": "none", "-": "dense", "E": "moe"}[p[1:]],
                            tuple(range(sub, sub + len(p)))))
        sub += len(p)
    if with_mtp:
        blocks.append(Block(len(parts), "dsa", "moe", (), mtp=True))
    return blocks


def from_params(params: dict, with_mtp: bool = True) -> Geometry:
    g = params["gdp"]
    if g["num_householder"] != 3 or params["squared_relu_tanh_clamp_scale"] != 16:
        raise ValueError("unsupported NemoChonk update count or activation")
    mtp = bool(params.get("mtp")) and with_mtp
    return Geometry(copy.deepcopy(params), parse_pattern(params["hybrid_layer_pattern"], mtp))


def load_params(path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def gguf_metadata(geo: Geometry, name: str = "NemoChonk tiny") -> list:
    """(key, value, type) in the order llama.cpp's converter writes the architecture keys."""
    p, a = geo.params, "nemochonk"
    moe, gdp, dsa = p["moe"], p["gdp"], p["dsa"]
    n = len(geo.blocks)
    kv = [
        ("general.architecture", a, "string"),
        ("general.name", name, "string"),
        (f"{a}.vocab_size", p["vocab_size"], "u32"),
        (f"{a}.context_length", p["max_position_embeddings"], "u32"),
        (f"{a}.embedding_length", p["dim"], "u32"),
        (f"{a}.block_count", n, "u32"),
        (f"{a}.feed_forward_length", [p["hidden_dim"] if b.ffn == "dense" else 0 for b in geo.blocks], "array:u32"),
        (f"{a}.attention.head_count", p["n_heads"], "u32"),
        (f"{a}.attention.head_count_kv", [0 if b.mixer == "gdp" else p["n_kv_heads"] for b in geo.blocks],
         "array:u32"),
        (f"{a}.attention.key_length", p["head_dim"], "u32"),
        (f"{a}.attention.value_length", p["head_dim"], "u32"),
        (f"{a}.attention.layer_norm_rms_epsilon", p["norm_eps"], "f32"),
    ]
    if geo.has_mtp:
        kv.append((f"{a}.nextn_predict_layers", 1, "u32"))
    kv += [
        (f"{a}.expert_count", moe["num_experts"], "u32"),
        (f"{a}.expert_used_count", moe["num_experts_per_tok"], "u32"),
        (f"{a}.expert_shared_count", moe["num_shared_experts"], "u32"),
        (f"{a}.expert_feed_forward_length", [moe["expert_hidden_dim"] if b.ffn == "moe" else 0 for b in geo.blocks],
         "array:u32"),
        (f"{a}.expert_weights_scale", moe["routed_scale"], "f32"),
        (f"{a}.expert_weights_norm", moe["renorm_strategy"] == "NORMALIZED_SIGMOID", "bool"),
        (f"{a}.expert_gating_func", 2, "u32"),
        (f"{a}.moe_latent_size", moe["expert_latent_dim"], "u32"),
        (f"{a}.attention.indexer.head_count", dsa["n_heads"], "u32"),
        (f"{a}.attention.indexer.key_length", dsa["head_dim"], "u32"),
        (f"{a}.attention.indexer.top_k", dsa["topk"], "u32"),
        (f"{a}.attention.layer_norm_epsilon", dsa["norm_eps"], "f32"),
        (f"{a}.ssm.conv_kernel", gdp["conv_kernel_size"], "u32"),
        (f"{a}.ssm.group_count", gdp["n_qk_heads"], "u32"),
        (f"{a}.ssm.state_size", gdp["qk_head_dim"], "u32"),
        (f"{a}.ssm.time_step_rank", gdp["n_v_heads"], "u32"),
        (f"{a}.ssm.inner_size", gdp["n_v_heads"] * gdp["v_head_dim"], "u32"),
        (f"{a}.router_bias_space", moe["router_bias_space"], "string"),
    ]
    if gdp["decay"]["lower_bound"] is not None:
        kv.append((f"{a}.ssm.decay_min", gdp["decay"]["lower_bound"], "f32"))
    kv.append((f"{a}.hyper_connection.count", p["residual"]["wide_residual"]["num_residuals"], "u32"))
    return kv


# The tiny model: every shape rule llama.cpp checks (state 128, v 64, conv 4, 3 streams, one shared expert),
# every block kind of the first 7 real blocks (GDP+dense, GDP alone, DSA+MoE, GDP+MoE) and an MTP block.
TINY_PARAMS = {
    "dim": 128, "n_layers": 12, "head_dim": 64, "hidden_dim": 256, "n_heads": 4, "n_kv_heads": 1,
    "norm_eps": 1e-05, "vocab_size": 256, "tied_embeddings": False, "max_position_embeddings": 4096,
    "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-06},
    "moe": {"num_experts": 16, "num_experts_per_tok": 4, "routed_scale": 3.16, "expert_hidden_dim": 96,
            "num_shared_experts": 1, "expert_latent_dim": 64, "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "norm_strategy": "megatron", "shortcut_moe": True,
            "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-06}},
    "hybrid_layer_pattern": "M-M*EMEM*EM-",
    "squared_relu_tanh_clamp_scale": 16.0,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
}


def tiny() -> Geometry:
    return from_params(TINY_PARAMS)


# The tiny model aligned for a TP2 column cut (PLAN-nc-tp-col-cut): every width the group's plan cuts by
# columns - a mixer's o_proj input (heads/tp * the head's v width: the GDP's v_head_dim, the DSA's
# head_dim), the dense FFN's down (hidden_dim/tp) - and every row-cut tensor's row width (dim) a whole
# number of the K-quants' 256-wide block, so a Q4_K / Q5_K / Q6_K / IQ4_XS dense pack cuts whole over a
# pair (the stock tiny's member widths - 64 / 128 / 128 - are not, and its planner refuses the pair on
# them).  The same block kinds, the MTP block and the vocab; a run-only geometry - no goldens are
# recorded for it (the fixtures' tests pin greedy identity against the stock tiny's tokens).
TINY_TP_PARAMS = {
    **TINY_PARAMS,
    "dim": 256, "hidden_dim": 512, "n_heads": 8,
    "gdp": {**TINY_PARAMS["gdp"], "n_qk_heads": 8, "n_v_heads": 8},
}


def tiny_tp() -> Geometry:
    return from_params(TINY_TP_PARAMS)


# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), the numbers of its params.json
NANO_PARAMS = {
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
    "norm_eps": 1e-05, "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576,
    "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06},
    "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096,
            "num_shared_experts": 1, "expert_latent_dim": 768, "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "norm_strategy": "megatron", "shortcut_moe": True,
            "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06}},
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "squared_relu_tanh_clamp_scale": 16.0,
    "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
}


def nano(with_mtp: bool = True) -> Geometry:
    return from_params(NANO_PARAMS, with_mtp)


# Mistral 5 Flash (NemoChonk-Flash-422B-A24B) at the tiny fixture's scale: the real file's 52-block
# block map (ref/PLAN-nemochonk.md 3F, re-derived from the GGUF headers) at the tiny model's dimensions,
# plus the two config values Flash's files carry that Nano's do not - the GDP decay floor
# ssm.decay_min = -20 and the router bias in logit space. The block map: the 12 DSA blocks (every one
# also MoE) at 3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48; the dense FFN at 0, 1, 50, 51; the 12
# FFN-less GDP blocks at 2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47; the other 24 GDP blocks carry
# MoE; MTP = blk.52. 92 sublayers = 40 GDP + 12 DSA mixers and 36 MoE + 4 dense FFN sublayers: no job
# may assume 40 blocks, and the roles below are what the fixture's file carries (the role-map test).
FLASH_PARAMS = {
    "dim": 128, "n_layers": 92, "head_dim": 64, "hidden_dim": 256, "n_heads": 4, "n_kv_heads": 1,
    "norm_eps": 1e-05, "vocab_size": 256, "tied_embeddings": False, "max_position_embeddings": 4096,
    "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-06},
    "moe": {"num_experts": 16, "num_experts_per_tok": 4, "routed_scale": 3.16, "expert_hidden_dim": 96,
            "num_shared_experts": 1, "expert_latent_dim": 64, "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "logit"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "norm_strategy": "megatron", "shortcut_moe": True,
            "dsa": {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-06}},
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    "squared_relu_tanh_clamp_scale": 16.0,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
            "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 3},
    "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
}


def flash() -> Geometry:
    return from_params(FLASH_PARAMS)
