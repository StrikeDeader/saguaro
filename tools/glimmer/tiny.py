"""The tiny Muse Glimmer fixtures: deterministic F32 weights in the real llama.cpp tensor layout, written as GGUF v3.

A tiny muse-glimmer trunk (4 layers = 3 local + 1 global) and a tiny DFlash2 drafter, both with the real hparam keys
(tools/glimmer/geometry.py) and the real tensor names/shapes (shrunk dims). Every tensor is F32 - the pure-math
reference the GL0 kernels test against; the real 30B model is Q4_K and the slice path (goldens.py slice) copies those
bytes untouched.

Weights are written in numpy order (out, in); the GGUF shape is the reversal (dim 0 varies fastest), which is what
llama.cpp's create_tensor expects. Norm weights carry the conversion-time `weight + 1` already folded in (so they sit
around 1.0); attn_k_norm is the identity (ones) the real converter produces, attn_q_norm absorbs the QK scale.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np

from . import gguf, geometry

SEED = 20261219


def _glimmer_specs(p: dict) -> list:
    """(name, numpy shape, kind). numpy shape is (out, in) for matmuls; the GGUF shape is its reversal."""
    E, V = p["n_embd"], p["vocab_size"]
    qdim, kdim, nff = p["n_head"] * p["head_dim"], p["n_head_kv"] * p["head_dim"], p["n_ff"]
    specs = [
        ("token_embd.weight", (V, E), "embd"),
        ("output_norm.weight", (E,), "norm"),
        ("output.weight", (V, E), "head"),
    ]
    for i in range(p["n_layer"]):
        b = f"blk.{i}."
        specs += [
            (b + "attn_norm.weight", (E,), "norm"),
            (b + "post_attention_norm.weight", (E,), "norm"),
            (b + "attn_q.weight", (qdim, E), "matmul"),
            (b + "attn_k.weight", (kdim, E), "matmul"),
            (b + "attn_v.weight", (kdim, E), "matmul"),
            (b + "attn_gate.weight", (qdim, E), "matmul"),
            (b + "attn_output.weight", (E, qdim), "matmul"),
            (b + "attn_q_norm.weight", (p["head_dim"],), "qnorm"),
            (b + "attn_k_norm.weight", (p["head_dim"],), "knorm"),
            (b + "ffn_norm.weight", (E,), "norm"),
            (b + "post_ffw_norm.weight", (E,), "norm"),
            (b + "ffn_gate.weight", (nff, E), "matmul"),
            (b + "ffn_up.weight", (nff, E), "matmul"),
            (b + "ffn_down.weight", (E, nff), "matmul"),
        ]
    return specs


def _dflash_specs(p: dict) -> list:
    """(name, numpy shape, kind).  The conv bases are [side][tap][channel] - llama.cpp's create_tensor
    declares {n_embd, kernel, 2}, so the reversal puts the channel fastest, the tap next and the side
    last, which is the layout build_dflash2_conv's side-strided view reads (the plan's load rule widens
    these BF16 pieces; the tiny file carries them F32)."""
    E, V = p["n_embd"], p["vocab_size"]
    qdim, kdim, nff = p["n_head"] * p["head_dim"], p["n_head_kv"] * p["head_dim"], p["n_ff"]
    n_inp = len(p["target_layers"]) * E
    groups = E // p["conv_group"]
    projected = 2 * p["conv_kernel"] * groups
    rank = p["selector_rank"]
    specs = [
        ("fc.weight", (E, n_inp), "matmul"),
        ("enc.output_norm.weight", (E,), "norm"),
        ("output_norm.weight", (E,), "norm"),
    ]
    for i in range(p["n_layer"]):
        b = f"blk.{i}."
        specs += [
            (b + "attn_norm.weight", (E,), "norm"),
            (b + "attn_q.weight", (qdim, E), "matmul"),
            (b + "attn_k.weight", (kdim, E), "matmul"),
            (b + "attn_v.weight", (kdim, E), "matmul"),
            (b + "attn_output.weight", (E, qdim), "matmul"),
            (b + "attn_q_norm.weight", (p["head_dim"],), "qnorm"),
            (b + "attn_k_norm.weight", (p["head_dim"],), "knorm"),
            (b + "ffn_norm.weight", (E,), "norm"),
            (b + "ffn_gate.weight", (nff, E), "matmul"),
            (b + "ffn_up.weight", (nff, E), "matmul"),
            (b + "ffn_down.weight", (E, nff), "matmul"),
            (b + "attn_conv_base", (2, p["conv_kernel"], E), "conv_base"),
            (b + "attn_conv_proj.weight", (projected, E), "conv_proj"),
            (b + "ffn_conv_base", (2, p["conv_kernel"], E), "conv_base"),
            (b + "ffn_conv_proj.weight", (projected, E), "conv_proj"),
        ]
    specs += [
        ("selector_hidden.weight", (rank, E), "selector"),
        ("selector_predecessor.weight", (V, rank), "selector"),
        ("selector_successor.weight", (V, rank), "selector"),
    ]
    return specs


def _value(kind: str, shape, fan_in: int, rng) -> np.ndarray:
    if kind == "embd":
        v = rng.normal(0.0, 1.0, shape)
    elif kind == "head":
        v = rng.normal(0.0, 1.0 / np.sqrt(fan_in), shape)
    elif kind in ("matmul", "fc", "conv_proj"):
        v = rng.normal(0.0, 1.0 / np.sqrt(fan_in), shape)
    elif kind in ("norm", "qnorm"):
        v = 1.0 + rng.normal(0.0, 0.1, shape)
    elif kind == "knorm":
        v = np.ones(shape, dtype=np.float32)
    elif kind in ("conv_base", "selector"):
        v = rng.normal(0.0, 0.1, shape)
    else:
        raise ValueError(kind)
    return np.asarray(v, dtype=np.float32)


def _weights(specs: list, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape, kind in specs:
        fan_in = shape[-1] if len(shape) > 1 else 1   # the input feature count for the matmul-like kinds
        out[name] = _value(kind, shape, max(fan_in, 1), rng)
    return out


def _write(path, metadata: list, specs: list, seed: int) -> pathlib.Path:
    vals = _weights(specs, seed)
    w = gguf.Writer()
    for k, v, t in metadata:
        w.add(k, v, t)
    for name, shape, _ in specs:
        w.add_tensor(name, list(reversed(shape)), "F32", gguf.encode("F32", vals[name]))
    return w.write(path)


def write_glimmer(path, seed: int = SEED) -> pathlib.Path:
    p = geometry.GLIMMER_PARAMS
    meta = geometry.gguf_metadata_glimmer() + geometry.tokenizer_keys(p["vocab_size"])
    return _write(path, meta, _glimmer_specs(p), seed)


def write_glimmer_wide(path, seed: int = SEED) -> pathlib.Path:
    """GL1.2's wide trunk (geometry.GLIMMER_WIDE_PARAMS): the TP4 / TP2 x 2 placement tests' pack."""
    p = geometry.GLIMMER_WIDE_PARAMS
    meta = geometry.gguf_metadata_glimmer("Muse Glimmer tiny wide", p) + geometry.tokenizer_keys(p["vocab_size"])
    return _write(path, meta, _glimmer_specs(p), seed)


def write_dflash(path, seed: int = SEED) -> pathlib.Path:
    p = geometry.DFLASH_PARAMS
    meta = geometry.gguf_metadata_dflash() + geometry.tokenizer_keys(p["vocab_size"])
    return _write(path, meta, _dflash_specs(p), seed)


def tokens(n: int = 40, seed: int = SEED + 1, vocab: int | None = None) -> list:
    vocab = vocab or geometry.GLIMMER_PARAMS["vocab_size"]
    return [int(t) for t in np.random.default_rng(seed).integers(0, vocab, n)]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()