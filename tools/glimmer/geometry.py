"""Muse Glimmer geometry: the tiny fixture configurations and the GGUF metadata keys llama.cpp's loaders read.

The key names and their types are taken from the real published headers (ref/scratch-headers/tools/headers.txt) and
from llama.cpp 3cf03257's loaders (src/models/muse-glimmer.cpp, src/models/dflash.cpp, src/llama-model.cpp). The tiny
models keep the real keys but shrink the dims; the real 30B model is Q4_K (the slice path copies those bytes).

muse-glimmer: a 4-layer trunk, 3 local (SWA, RoPE) + 1 global (NoPE) layer, gated attention with QK-norm, sandwich
post-norms, and a tanh-softcapped head. dflash: a DFlash2 drafter (conv + selector) for that trunk.
"""
from __future__ import annotations

# The tiny muse-glimmer trunk: 4 layers = 3 local (is_swa, RoPE) + 1 global (NoPE). Real hparam keys, small dims.
GLIMMER_PARAMS = {
    "vocab_size": 256, "context_length": 4096, "n_embd": 128, "n_layer": 4, "n_ff": 256,
    "n_head": 2, "n_head_kv": 1, "head_dim": 64, "norm_eps": 1e-5, "post_norm_eps": 1e-8,
    "rope_freq_base": 500000.0, "rope_dim": 64, "sliding_window": 2048,
    "swa_pattern": [True, True, True, False],   # is_swa(il): True = local (RoPE + SWA), False = global (NoPE)
    "softcap": 20.0, "logit_scale": 0.1961161345243454,
}

# GL1.2's wide variant (no golden; the placement tests compare every layout with the one-card run on it):
# 8 Q / 2 K/V heads and 512 FFN rows so TP4 cuts the heads, the K/V heads (replicated at TP4: 2 per 4)
# and the FFN rows; 6 layers, a global layer in each half, so a 2-stage split holds global state on both.
GLIMMER_WIDE_PARAMS = dict(GLIMMER_PARAMS, n_head=8, n_head_kv=2, n_ff=512, n_layer=6,
                           swa_pattern=[True, True, False, True, True, False])

# The tiny DFlash2 drafter for the trunk above. conv_group divides n_embd; top_k*(top_k+1) <= n_embd (llama.cpp
# checks both when selector_hidden.weight is present). target_layers index the trunk (dflash needs len* n_embd -> fc).
DFLASH_PARAMS = {
    "vocab_size": 256, "context_length": 4096, "n_embd": 128, "n_layer": 2, "n_ff": 256,
    "n_head": 2, "n_head_kv": 1, "head_dim": 64, "norm_eps": 1e-5, "rope_freq_base": 500000.0,
    "sliding_window": 2048, "swa_pattern": [True, True], "causal": False,
    "block_size": 16, "conv_kernel": 2, "conv_group": 16, "selector_rank": 64, "selector_top_k": 10,
    "target_layers": [1, 2],
}


def gguf_metadata_glimmer(name: str = "Muse Glimmer tiny", p: dict | None = None) -> list:
    """(key, value, type) for the tiny muse-glimmer GGUF, in the real header's key order."""
    p, a = p or GLIMMER_PARAMS, "muse-glimmer"
    return [
        ("general.architecture", a, "string"),
        ("general.name", name, "string"),
        (f"{a}.vocab_size", p["vocab_size"], "u32"),
        (f"{a}.context_length", p["context_length"], "u32"),
        (f"{a}.embedding_length", p["n_embd"], "u32"),
        (f"{a}.block_count", p["n_layer"], "u32"),
        (f"{a}.feed_forward_length", p["n_ff"], "u32"),
        (f"{a}.attention.head_count", p["n_head"], "u32"),
        (f"{a}.attention.head_count_kv", p["n_head_kv"], "u32"),
        (f"{a}.attention.key_length", p["head_dim"], "u32"),
        (f"{a}.attention.value_length", p["head_dim"], "u32"),
        (f"{a}.attention.layer_norm_rms_epsilon", p["norm_eps"], "f32"),
        (f"{a}.rope.freq_base", p["rope_freq_base"], "f32"),
        (f"{a}.rope.freq_base_swa", p["rope_freq_base"], "f32"),
        (f"{a}.rope.dimension_count", p["rope_dim"], "u32"),
        (f"{a}.attention.sliding_window", p["sliding_window"], "u32"),
        (f"{a}.attention.sliding_window_pattern", p["swa_pattern"], "array:bool"),
        (f"{a}.final_logit_softcapping", p["softcap"], "f32"),
        (f"{a}.logit_scale", p["logit_scale"], "f32"),
    ]


def gguf_metadata_dflash(name: str = "Muse Glimmer tiny DFlash2") -> list:
    """(key, value, type) for the tiny dflash GGUF. target_layers is array:i32 (llama.cpp reads it into a
    vector<int32_t>); the conv/selector keys are required once selector_hidden.weight is present."""
    p, a = DFLASH_PARAMS, "dflash"
    return [
        ("general.architecture", a, "string"),
        ("general.name", name, "string"),
        (f"{a}.vocab_size", p["vocab_size"], "u32"),
        (f"{a}.context_length", p["context_length"], "u32"),
        (f"{a}.embedding_length", p["n_embd"], "u32"),
        (f"{a}.block_count", p["n_layer"], "u32"),
        (f"{a}.feed_forward_length", p["n_ff"], "u32"),
        (f"{a}.attention.head_count", p["n_head"], "u32"),
        (f"{a}.attention.head_count_kv", p["n_head_kv"], "u32"),
        (f"{a}.attention.causal", p["causal"], "bool"),
        (f"{a}.attention.key_length", p["head_dim"], "u32"),
        (f"{a}.attention.value_length", p["head_dim"], "u32"),
        (f"{a}.attention.layer_norm_rms_epsilon", p["norm_eps"], "f32"),
        (f"{a}.rope.freq_base", p["rope_freq_base"], "f32"),
        (f"{a}.attention.sliding_window", p["sliding_window"], "u32"),
        (f"{a}.attention.sliding_window_pattern", p["swa_pattern"], "array:bool"),
        (f"{a}.block_size", p["block_size"], "u32"),
        (f"{a}.conv_kernel_size", p["conv_kernel"], "u32"),
        (f"{a}.conv_group_size", p["conv_group"], "u32"),
        (f"{a}.selector_rank", p["selector_rank"], "u32"),
        (f"{a}.selector_top_k", p["selector_top_k"], "u32"),
        (f"{a}.target_layers", p["target_layers"], "array:i32"),
    ]


def tokenizer_keys(vocab: int) -> list:
    """A minimal tokenizer (as tools/nemochonk writes): the loaders need the token table for n_vocab; the fixture
    driver feeds explicit token ids, so the pre-tokenizer never runs."""
    return [
        ("tokenizer.ggml.model", "test", "string"),
        ("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(vocab)], "array:string"),
        ("tokenizer.ggml.scores", [0.0] * vocab, "array:f32"),
    ]