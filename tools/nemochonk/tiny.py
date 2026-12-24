"""The tiny NemoChonk model: deterministic weights in the release layout's value grid (MXFP4 experts, BF16-exact
dense, F32 small tensors), written as a GGUF under either name map.

  layout "mx":  MXFP4 experts, BF16 dense, F32 where the converter keeps F32 (the ggml-org MXFP4+BF16 layout)
  layout "mx-mixed": like "mx", but ffn_down_exps.weight is BF16 (up stays MXFP4) - the mixed-stride fixture
  layout "f32": every tensor F32 holding the same values (the pure-math reference)
  names "blk" (llama.cpp) or "orig" (the release's safetensors names; same tensors, same bytes)

The stored values are llama.cpp's converted ones: sigmoids of the stream logits folded, retention as a diagonal
3x3, -exp(A_log), k/v/beta rows in the update-major order (conversion/nemochonk.py).
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np

from . import gguf, names
from .geometry import TINY_PARAMS, Geometry, from_params, gguf_metadata, tiny

SEED = 20261218


def _values(geo: Geometry, seed: int = SEED) -> dict:
    """blk name -> (numpy float32 array in numpy order, MXFP4 (codes, exps) or None)."""
    rng = np.random.default_rng(seed)
    out = {}
    mf = geo.params["residual"]["wide_residual"]["retention"]["max_forget"]
    for s in names.specs(geo):
        shape = tuple(reversed(s.shape))
        k = s.kind
        if s.expert:
            codes = rng.integers(0, 16, size=shape, dtype=np.uint8)
            exps = rng.integers(122, 125, size=shape[:-1] + (shape[-1] // 32,), dtype=np.uint8)
            v = gguf.mxfp4_decode(gguf.mxfp4_from_codes(codes, exps), int(np.prod(shape))).reshape(shape)
            out[s.blk] = (v, (codes, exps))
            continue
        if k.startswith(("hc_attn_read", "hc_ffn_read", "hc_moe_read", "hc_head_read")):
            v = 1 / (1 + np.exp(-rng.normal(0.0, 1.0, shape)))
        elif k.startswith(("hc_attn_write", "hc_ffn_write")):
            v = 2 / (1 + np.exp(-rng.normal(-1.0, 0.5, shape)))
        elif k.startswith(("hc_attn_mix", "hc_ffn_mix")):
            v = np.diag(1 - mf / (1 + np.exp(rng.normal(3.0, 1.0, shape[0]))))
        elif k == "ssm_a.weight":
            v = -np.exp(np.log(rng.uniform(1.0, 8.0, shape)))
        elif k == "ssm_dt.bias":
            v = rng.normal(0.0, 0.5, shape)
        elif k == "ssm_conv1d.weight":
            v = rng.normal(0.0, 0.5, shape)
        elif k == "exp_probs_b.bias":
            v = rng.normal(0.0, 0.1, shape)
        elif k == "indexer.q_norm.bias":
            v = 1 + rng.normal(0.0, 0.1, shape)
        elif k == "indexer.k_norm.bias":
            v = 0.5 + rng.normal(0.0, 0.1, shape)
        elif k == "indexer.attn_q_b.weight":
            # heads 0-1 lean positive, so a key with every head's relu at 0 (a score tie at 0) stays rare
            v = rng.normal(0.0, 1.0 / np.sqrt(shape[-1]), shape)
            v[: 2 * geo.params["dsa"]["head_dim"]] += 0.5 / np.sqrt(shape[-1])
        elif k.endswith("norm.weight"):
            v = 1 + rng.normal(0.0, 0.1, shape)
        elif k == "token_embd.weight":
            v = rng.normal(0.0, 1.0, shape)
        else:
            v = rng.normal(0.0, 1.0 / np.sqrt(shape[-1]), shape)
        v = np.asarray(v, dtype=np.float32)
        if not s.f32:
            v = gguf.bf16_round(v)
        out[s.blk] = (v, None)
    return out


def tokens(n: int = 40, seed: int = SEED + 1, vocab: int | None = None) -> list:
    vocab = vocab or tiny().params["vocab_size"]
    return [int(t) for t in np.random.default_rng(seed).integers(0, vocab, n)]


def write(path, layout: str = "mx", names_map: str = "blk", geo: Geometry | None = None,
          seed: int = SEED, kq: dict | None = None) -> pathlib.Path:
    """kq (PLAN-nc-tp-col-cut's fixtures): blk-name suffix -> a K-quant / IQ type name; the matching
    tensors' rows are whole 256-blocks become random super-blocks of that type (gguf.kq_blocks), the
    others keep the layout's type - a K-quant tensor's row width must be a whole number of blocks, so
    on the stock tiny's geometry (E = 128) the row-cut tensors cannot carry one and stay as they are."""
    geo = geo or tiny()
    vals = _values(geo, seed)
    rng = np.random.default_rng(seed + 777)   # the K-quant blocks' draws, separate from the values'
    w = gguf.Writer()
    for k, v, t in gguf_metadata(geo, f"NemoChonk tiny {layout}"):
        w.add(k, v, t)
    V = geo.params["vocab_size"]
    w.add("tokenizer.ggml.model", "test", "string")
    w.add("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(V)], "array:string")
    w.add("tokenizer.ggml.scores", [0.0] * V, "array:f32")
    for s in names.specs(geo):
        v, mx = vals[s.blk]
        name = s.blk if names_map == "blk" else names.orig_name(geo, s)
        _add_tensor(w, s, v, mx, name, layout, kq, rng)
    return w.write(path)


def _add_tensor(w, s, v, mx, name: str, layout: str, kq: dict | None = None, rng=None) -> None:
    """One spec's tensor under its name, in the layout's value grid (write / write_trunk / write_mtp share it)."""
    if kq and not s.expert and s.shape:
        for suffix, t in kq.items():
            if s.blk.endswith(suffix) and s.shape[0] % 256 == 0:
                w.add_tensor(name, s.shape, t, gguf.kq_blocks(t, int(np.prod(s.shape)), rng))
                return
    if layout == "f32":
        w.add_tensor(name, s.shape, "F32", gguf.encode("F32", v))
    elif s.expert:
        if layout == "mx-mixed" and s.blk.endswith("ffn_down_exps.weight"):
            w.add_tensor(name, s.shape, "BF16", gguf.encode("BF16", v))
        else:
            w.add_tensor(name, s.shape, "MXFP4", gguf.mxfp4_from_codes(*mx))
    else:
        t = "F32" if s.f32 else "BF16"
        w.add_tensor(name, s.shape, t, gguf.encode(t, v))


def trunk_geo() -> Geometry:
    """The tiny model's trunk: the same blocks without the MTP block (the metadata's block_count, nextn_predict_layers
    and the per-block arrays shrink with it)."""
    return from_params(TINY_PARAMS, with_mtp=False)


def write_trunk(path, layout: str = "mx", names_map: str = "blk", geo: Geometry | None = None,
                seed: int = SEED) -> pathlib.Path:
    """The main pack of the two-file layout: every tensor but the MTP block's, the same bytes as write()'s for
    them (the MTP block is the last spec, so every earlier draw is unchanged)."""
    return write(path, layout, names_map, geo=geo or trunk_geo(), seed=seed)


def write_mtp(path, names_map: str = "blk", layout: str = "mx", geo: Geometry | None = None,
              seed: int = SEED) -> pathlib.Path:
    """The second file of the two-file layout: the MTP block's tensors alone, under either name map, and no
    metadata (the Model's reader maps the names; it does not read the geometry). The bytes are write()'s for
    those tensors.  names_map "nextn": the release's self-contained nextn file (blk names, plus copies of the
    trunk's token_embd.weight and output.weight, as mtp-NemoChonk-*.gguf carries them)."""
    geo = geo or tiny()
    vals = _values(geo, seed)
    w = gguf.Writer()
    for s in names.specs(geo):
        shared = names_map == "nextn" and s.block < 0 and s.blk in ("token_embd.weight", "output.weight")
        if not shared and (s.block < 0 or not geo.blocks[s.block].mtp):
            continue
        v, mx = vals[s.blk]
        name = s.blk if names_map in ("blk", "nextn") else names.orig_name(geo, s)
        _add_tensor(w, s, v, mx, name, layout)
    return w.write(path)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
