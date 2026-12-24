#!/usr/bin/env python3
"""tools/qwen4/make_synthetic.py - a synthetic Flash-Next-sized Qwen4 GGUF: random weights, the real dims, the
256-wide QSA indexer (16 heads), PLE. For the pre-release cross-check (tools/qwen4/crosscheck.py): the compiled
engine (saguaro-qfn) on the same token ids must stay as close to llama.cpp's logits as the bar says.

The tensor types mirror Qwen3.8-Flash-Next UD-Q4_K_XL (Q4_K gate/up, Q5_1 down, Q8_0 dense, BF16 indexer, F32 small
ones, IQ4_NL PLE table), so the engine reads it with the kernels it uses for real files. The compiled engine pins
48 layers and its prompt / verify paths top-10 of at most 512 experts, so the file is the flagship's target shape: 48
layers, 512 experts top-10 (about 80 GB);
the PLE hash vocabularies are small (the table is ~16 K rows). Metadata and the tokenizer are copied from a real
Flash-Next shard (--template); the Qwen4 keys are overridden.

    make_synthetic.py --template FLASH_NEXT_SHARD1.gguf --out DIR [--seed 1] [--dry-run]
    make_synthetic.py --tiny --out DIR                      a few-KB file of the same layout (the self-test)
    --mtp: also the in-file MTP block (blk.48, llama.cpp master's qwen4exp names: nextn.eh_proj / enorm / hnorm per
    stream / hc_head_*), for the drafter check (tools/mtp_from_gguf.py builds saguaro-qfn's drafter from it)
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np

GGUF_MAGIC = 0x46554747
ALIGN = 32
TYPE = {"F32": 0, "F16": 1, "Q5_1": 7, "Q8_0": 8, "Q4_K": 12, "IQ4_NL": 20, "BF16": 30}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q5_1": (32, 24), "Q8_0": (32, 34), "Q4_K": (256, 144),
         "IQ4_NL": (32, 18)}
META = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6, "bool": 7, "string": 8, "array": 9,
        "u64": 10, "i64": 11, "f64": 12}
META_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Dims:
    """The file's dims: Flash-Next's (512 experts top-10, what the compiled prompt / verify paths take), with Qwen4's indexer (16 x 256)."""
    def __init__(self, tiny: bool = False):
        if tiny:
            self.layers, self.embd, self.heads, self.kv, self.hd, self.rot = 8, 256, 2, 1, 256, 64
            self.k_heads, self.v_heads, self.state, self.conv = 2, 4, 128, 4
            self.idx_heads, self.idx_dim, self.hc, self.hc_lr = 4, 256, 4, 32
            self.experts, self.used, self.ff, self.vocab = 16, 4, 256, 512
            self.ple_dim, self.ple_vocab = 32, 17
        else:
            self.layers, self.embd, self.heads, self.kv, self.hd, self.rot = 48, 2560, 24, 2, 256, 64
            self.k_heads, self.v_heads, self.state, self.conv = 16, 48, 128, 4
            self.idx_heads, self.idx_dim, self.hc, self.hc_lr = 16, 256, 4, 320
            self.experts, self.used, self.ff, self.vocab = 512, 10, 640, 248320
            self.ple_dim, self.ple_vocab = 160, 1009
        self.ple_ngram, self.ple_per = 3, 8
        self.ple_heads = (self.ple_ngram - 1) * self.ple_per


# ------------------------------------------------------------------------------------------------ metadata
def read_template_kv(path: pathlib.Path) -> list[tuple[str, bytes]]:
    """Every key of the template's header with its raw typed value bytes (written back verbatim)."""
    out = []
    with path.open("rb") as fh:
        magic, version, n_t, n_kv = struct.unpack("<IIQQ", fh.read(24))
        if magic != GGUF_MAGIC or version != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")

        def s() -> bytes:
            raw = fh.read(8)
            (n,) = struct.unpack("<Q", raw)
            return raw + fh.read(n)

        def value(t: int) -> bytes:
            if t == META["string"]:
                return s()
            if t == META["array"]:
                head = fh.read(12)
                et, count = struct.unpack("<IQ", head)
                if et == META["string"]:
                    return head + b"".join(s() for _ in range(count))
                return head + fh.read(META_SIZE[et] * count)
            return fh.read(META_SIZE[t])

        for _ in range(n_kv):
            kraw = s()
            key = kraw[8:].decode("utf-8")
            traw = fh.read(4)
            (t,) = struct.unpack("<I", traw)
            out.append((key, traw + value(t)))
    return out


def kv_str(v: str) -> bytes:
    b = v.encode("utf-8")
    return struct.pack("<I", META["string"]) + struct.pack("<Q", len(b)) + b


def kv_u32(v: int) -> bytes:
    return struct.pack("<II", META["u32"], v)


def kv_f32(v: float) -> bytes:
    return struct.pack("<If", META["f32"], v)


def kv_arr(kind: str, vals: list) -> bytes:
    fmt = {"u32": "I", "u64": "Q", "i32": "i", "f32": "f"}[kind]
    return struct.pack("<IIQ", META["array"], META[kind], len(vals)) + struct.pack(f"<{len(vals)}{fmt}", *vals)


def kv_strs(vals: list[str]) -> bytes:
    out = struct.pack("<IIQ", META["array"], META["string"], len(vals))
    for v in vals:
        b = v.encode("utf-8")
        out += struct.pack("<Q", len(b)) + b
    return out


def qwen4_keys(d: Dims, mtp: bool = False) -> dict[str, bytes]:
    p = "qwen4exp."
    vocab = []
    n = d.ple_vocab
    while len(vocab) < d.ple_heads:   # distinct primes from ple_vocab up, as the converter derives them
        if all(n % k for k in range(2, int(n ** 0.5) + 1)):
            vocab.append(n)
        n += 1
    offs = [sum(vocab[:i]) for i in range(len(vocab))]
    ratios = [4 if l % 4 == 3 else 0 for l in range(d.layers)] + ([4] if mtp else [])
    return {
        "general.architecture": kv_str("qwen4exp"),
        "general.name": kv_str("Synthetic Qwen4 (Flash-Next size, indexer 16 x 256, PLE) - random weights"),
        p + "block_count": kv_u32(d.layers + (1 if mtp else 0)), p + "embedding_length": kv_u32(d.embd),
        **({p + "nextn_predict_layers": kv_u32(1)} if mtp else {}),
        p + "attention.head_count": kv_u32(d.heads), p + "attention.head_count_kv": kv_u32(d.kv),
        p + "attention.key_length": kv_u32(d.hd), p + "attention.value_length": kv_u32(d.hd),
        p + "rope.dimension_count": kv_u32(d.rot), p + "rope.freq_base": kv_f32(1e7),
        p + "rope.dimension_sections": kv_arr("i32", [11, 11, 10, 0]),
        p + "attention.layer_norm_rms_epsilon": kv_f32(1e-6),
        p + "expert_count": kv_u32(d.experts), p + "expert_used_count": kv_u32(d.used),
        p + "expert_feed_forward_length": kv_u32(d.ff), p + "expert_shared_feed_forward_length": kv_u32(d.ff),
        p + "ssm.conv_kernel": kv_u32(d.conv), p + "ssm.state_size": kv_u32(d.state),
        p + "ssm.group_count": kv_u32(d.k_heads), p + "ssm.time_step_rank": kv_u32(d.v_heads),
        p + "ssm.inner_size": kv_u32(d.state * d.v_heads), p + "full_attention_interval": kv_u32(4),
        p + "hyper_connection.count": kv_u32(d.hc), p + "hyper_connection.low_rank": kv_u32(d.hc_lr),
        p + "attention.indexer.head_count": kv_u32(d.idx_heads), p + "attention.indexer.key_length": kv_u32(d.idx_dim),
        p + "attention.indexer.top_k": kv_u32(2048), p + "attention.compress_ratios": kv_arr("u32", ratios),
        p + "ple.layers": kv_arr("u32", [1]), p + "ple.ngram_size": kv_u32(d.ple_ngram),
        p + "ple.heads_per_ngram": kv_u32(d.ple_per), p + "ple.conv_kernel": kv_u32(4),
        p + "ple.eos_token_id": kv_u32(248044), p + "embedding_length_per_layer_input": kv_u32(d.ple_dim),
        p + "ple.layer_multipliers": kv_arr("u64", [23703573157769, 20109073645365, 8052911324071]),
        p + "ple.head_offsets": kv_arr("u64", offs), p + "ple.head_vocab_sizes": kv_arr("u64", vocab),
    }, sum(vocab)


def tiny_tokenizer(vocab: int) -> dict[str, bytes]:
    toks = [f"t{i}" for i in range(vocab)]
    return {"tokenizer.ggml.model": kv_str("gpt2"), "tokenizer.ggml.pre": kv_str("qwen35"),
            "tokenizer.ggml.tokens": kv_strs(toks), "tokenizer.ggml.token_type": kv_arr("i32", [1] * vocab),
            "tokenizer.ggml.merges": kv_strs([]), "tokenizer.ggml.eos_token_id": kv_u32(vocab - 1)}


# ------------------------------------------------------------------------------------------------ tensors
def tensor_list(d: Dims, ple_rows: int, mtp: bool = False) -> list[tuple[str, list[int], str, float]]:
    """(name, GGUF shape, type, the weights' scale); the shapes as llama.cpp's qwen4exp loader creates them."""
    N, H, LR, E, FF, V = d.embd, d.hc * d.embd, d.hc_lr, d.experts, d.ff, d.vocab
    C = 2 * d.state * d.k_heads + d.state * d.v_heads
    VD = d.state * d.v_heads
    t = [("token_embd.weight", [N, V], "Q8_0", 1.0), ("output.weight", [N, V], "Q8_0", N ** -0.5),
         ("output_hc_down.weight", [H, LR], "Q8_0", H ** -0.5), ("output_hc_up.weight", [LR, H], "Q8_0", LR ** -0.5),
         ("output_hc_norm.weight", [H], "F32", -1.0), ("per_layer_token_embd.weight", [d.ple_dim, ple_rows], "IQ4_NL", 1.0)]
    for l in range(d.layers + (1 if mtp else 0)):
        b = f"blk.{l}."
        t += [(b + "hc_attn_down.weight", [H, LR], "Q8_0", H ** -0.5), (b + "hc_attn_up.weight", [LR, H], "Q8_0", LR ** -0.5),
              (b + "hc_attn_inject.weight", [H, d.hc], "F32", H ** -0.5), (b + "hc_attn_norm.weight", [H], "F32", -1.0),
              (b + "hc_ffn_down.weight", [H, LR], "Q8_0", H ** -0.5), (b + "hc_ffn_up.weight", [LR, H], "Q8_0", LR ** -0.5),
              (b + "hc_ffn_inject.weight", [H, d.hc], "F32", H ** -0.5), (b + "hc_ffn_norm.weight", [H], "F32", -1.0),
              (b + "ffn_gate_inp.weight", [N, E], "F32", N ** -0.5), (b + "ffn_gate_inp_shexp.weight", [N], "F32", N ** -0.5),
              (b + "ffn_gate_shexp.weight", [N, FF], "Q8_0", N ** -0.5), (b + "ffn_up_shexp.weight", [N, FF], "Q8_0", N ** -0.5),
              (b + "ffn_down_shexp.weight", [FF, N], "Q8_0", FF ** -0.5),
              (b + "ffn_gate_exps.weight", [N, FF, E], "Q4_K", N ** -0.5), (b + "ffn_up_exps.weight", [N, FF, E], "Q4_K", N ** -0.5),
              (b + "ffn_down_exps.weight", [FF, N, E], "Q5_1", FF ** -0.5)]
        if l % 4 == 3 or l == d.layers:   # (the MTP block is a QSA layer too)
            Q = d.idx_heads * d.idx_dim
            t += [(b + "attn_q.weight", [N, 2 * d.heads * d.hd], "Q8_0", N ** -0.5),
                  (b + "attn_k.weight", [N, d.kv * d.hd], "Q8_0", N ** -0.5), (b + "attn_v.weight", [N, d.kv * d.hd], "Q8_0", N ** -0.5),
                  (b + "attn_output.weight", [d.heads * d.hd, N], "Q8_0", (d.heads * d.hd) ** -0.5),
                  (b + "attn_q_norm.weight", [d.hd], "F32", -1.0), (b + "attn_k_norm.weight", [d.hd], "F32", -1.0),
                  (b + "indexer.q_proj.weight", [N, Q], "BF16", N ** -0.5), (b + "indexer.k_proj.weight", [N, d.idx_dim], "BF16", N ** -0.5),
                  (b + "indexer.q_norm.weight", [d.idx_dim], "F32", -1.0), (b + "indexer.k_norm.weight", [d.idx_dim], "F32", -1.0)]
        else:
            t += [(b + "attn_qkv.weight", [N, C], "Q8_0", N ** -0.5), (b + "attn_gate.weight", [N, VD], "Q8_0", N ** -0.5),
                  (b + "ssm_out.weight", [VD, N], "Q8_0", VD ** -0.5), (b + "ssm_conv1d.weight", [d.conv, C], "F32", 0.3),
                  (b + "ssm_alpha.weight", [N, d.v_heads], "F32", N ** -0.5), (b + "ssm_beta.weight", [N, d.v_heads], "F32", N ** -0.5),
                  (b + "ssm_a", [d.v_heads], "F32", -2.0), (b + "ssm_dt.bias", [d.v_heads], "F32", 0.5),
                  (b + "ssm_norm.weight", [d.state], "F32", -1.0)]
        if l == d.layers:   # the MTP block: an attention layer fed by eh_proj([enorm(e) ; hnorm_s(h)]), its own head mixer
            t += [(b + "nextn.eh_proj.weight", [2 * N, N], "Q8_0", (2 * N) ** -0.5), (b + "nextn.enorm.weight", [N], "F32", -1.0),
                  (b + "nextn.hnorm.weight", [N, d.hc], "F32", -1.0), (b + "nextn.hc_head_norm.weight", [N, d.hc], "F32", -1.0),
                  (b + "nextn.hc_head_down.weight", [H, LR], "Q8_0", H ** -0.5), (b + "nextn.hc_head_up.weight", [LR, H], "Q8_0", LR ** -0.5)]
        if l == 1:
            t += [(b + "ple_key.weight", [N, H], "Q8_0", N ** -0.5), (b + "ple_value.weight", [N, N], "Q8_0", N ** -0.5),
                  (b + "ple_norm_key.weight", [H], "F32", -1.0), (b + "ple_norm_query.weight", [H], "F32", -1.0),
                  (b + "ple_norm_conv.weight", [H], "F32", -1.0), (b + "ple_conv1d.weight", [4, H], "F32", 0.3)]
    return t


def nbytes(shape: list[int], ty: str) -> int:
    n = 1
    for x in shape:
        n *= x
    be, bb = BLOCK[ty]
    assert n % be == 0, (shape, ty)
    return n // be * bb


def data(rng: np.random.Generator, shape: list[int], ty: str, scale: float, gain: float) -> bytes:
    """Random weights of `ty` at std ~ gain * scale (scale -1: norm gammas around 1; -2: ssm_a, negative)."""
    n = 1
    for x in shape:
        n *= x
    if ty in ("F32", "BF16", "F16"):
        if scale == -1.0:
            v = 1.0 + 0.1 * rng.standard_normal(n, dtype=np.float32)
        elif scale == -2.0:
            v = -rng.uniform(0.5, 4.0, n).astype(np.float32)
        else:
            v = (gain * scale) * rng.standard_normal(n, dtype=np.float32)
        if ty == "F32":
            return v.astype("<f4").tobytes()
        if ty == "F16":
            return v.astype("<f2").tobytes()
        return (v.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
    be, bb = BLOCK[ty]
    nb = n // be
    blk = np.frombuffer(rng.bytes(nb * bb), dtype=np.uint8).reshape(nb, bb).copy()
    sigma = gain * scale
    # the fp16 scales: small and finite (the codes are random bytes, any of which decodes)
    if ty == "Q8_0":
        blk[:, 0:2] = np.full((nb, 1), sigma / 73.0, dtype="<f2").view(np.uint8)
    elif ty == "IQ4_NL":
        blk[:, 0:2] = np.full((nb, 1), sigma / 60.0, dtype="<f2").view(np.uint8)
    elif ty == "Q5_1":   # d, m: values d q + m, q in 0..31
        blk[:, 0:2] = np.full((nb, 1), sigma / 9.0, dtype="<f2").view(np.uint8)
        blk[:, 2:4] = np.full((nb, 1), -16.0 * sigma / 9.0, dtype="<f2").view(np.uint8)
    elif ty == "Q4_K":   # d, dmin: values d sc q - dmin m, sc / m 6-bit, q 4-bit
        blk[:, 0:2] = np.full((nb, 1), sigma / 240.0, dtype="<f2").view(np.uint8)
        blk[:, 2:4] = np.full((nb, 1), 7.5 * sigma / 240.0, dtype="<f2").view(np.uint8)
    return blk.tobytes()


def write(out: pathlib.Path, d: Dims, template: pathlib.Path | None, seed: int, gain: float, dry_run: bool,
          mtp: bool = False) -> pathlib.Path:
    keys, ple_rows = qwen4_keys(d, mtp)
    kv: list[tuple[str, bytes]] = []
    if template is not None:
        for k, raw in read_template_kv(template):
            if k.startswith("qwen4exp.") or k in keys or k.startswith("split.") or k == "general.alignment":
                continue
            kv.append((k, raw))
    else:
        keys.update(tiny_tokenizer(d.vocab))
    kv += list(keys.items())
    tensors = tensor_list(d, ple_rows, mtp)
    total = sum(nbytes(s, ty) for _, s, ty, _ in tensors)
    path = out / ("Qwen4-Synthetic-Flash-Wide-PLE" + ("-MTP" if mtp else "") + ".gguf")
    print(f"{path}: {len(tensors)} tensors, {total / 1e9:.2f} GB, {len(kv)} metadata keys "
          f"({d.layers} layers, hidden {d.embd}, indexer {d.idx_heads} x {d.idx_dim}, {d.experts} experts top-{d.used}, "
          f"PLE table {ple_rows} rows)")
    if dry_run:
        return path
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with path.open("wb") as fh:
        fh.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), len(kv)))
        for k, raw in kv:
            kb = k.encode("utf-8")
            fh.write(struct.pack("<Q", len(kb)) + kb + raw)
        off = 0
        for name, shape, ty, _ in tensors:
            nb_ = name.encode("utf-8")
            fh.write(struct.pack("<Q", len(nb_)) + nb_ + struct.pack("<I", len(shape)) +
                     struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", TYPE[ty], off))
            off += (nbytes(shape, ty) + ALIGN - 1) // ALIGN * ALIGN
        fh.write(b"\0" * ((-fh.tell()) % ALIGN))
        for i, (name, shape, ty, scale) in enumerate(tensors):
            b = data(rng, shape, ty, scale, gain)
            fh.write(b + b"\0" * ((-len(b)) % ALIGN))
            if i % 50 == 0 and template is not None:
                print(f"  {i}/{len(tensors)} {name}", flush=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", type=pathlib.Path, help="a real Qwen3.8-Flash-Next shard 1 (metadata + tokenizer)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gain", type=float, default=0.5, help="the weights' std as a fraction of 1/sqrt(fan-in)")
    ap.add_argument("--tiny", action="store_true", help="a few-KB file of the same layout (self-test)")
    ap.add_argument("--dry-run", action="store_true", help="say what would be written")
    ap.add_argument("--mtp", action="store_true", help="also the in-file MTP block (the drafter check)")
    a = ap.parse_args()
    if not a.tiny and a.template is None:
        ap.error("--template is required (the tokenizer comes from a real Flash-Next file), or --tiny")
    write(a.out, Dims(a.tiny), None if a.tiny else a.template, a.seed, a.gain, a.dry_run, a.mtp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
