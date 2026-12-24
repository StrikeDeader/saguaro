"""tools/ds4/requant_q6k.py - the X11 requant recipe: dense Q6_K from a GGUF's Q8_0 / BF16 / F16 / F32 matrices.

    python tools/ds4/requant_q6k.py --in  <model>.gguf --out <model>-q6kdense.gguf \
        [--match REGEX ...] [--imatrix <file>.imatrix] [--dry-run]
    python tools/ds4/requant_q6k.py --self-test [scratch-dir]

The UD-IQ2_XXS-with-Q6_K-dense line (the FUTURE-IMPROVEMENTS entry the X11 plan opens): the engine reads dense
matrices as BF16, Q8_0 or a GGML block type, and a Q6_K dense row goes through ds4_iq's GEMV - through the tuned
q6k_mmv_kernel when SAGUARO_DS4_Q6K_MMV=1 (tests/ds4_q6k_mmv_test pins its bits, ds4_q6k_mmv_bench times it on the
card).  A GGUF that keeps its attention and shared experts in BF16 or Q8_0 carries them at 16 or 8.5 bits a value;
this rewrites them as Q6_K - 6.5625 a value, ggml's block_q6_K to the byte - so the card gets the dense GEMV path at
two thirds of BF16's bytes and a third of Q8_0's, the extra resolution carried in each 256-block's 16 int8
sub-scales.

The recipe, per 256-value block (ggml's layout: ql[128] the low nibbles, qh[64] the high twos, scales[16] the int8 a
16-value group, d the F16; dequantized as (d * scale) * (q - 32), the two products in that order - the rule
ds4_q6k.cuh and the kernels hold):
  d = FP16_RNE(block_absmax / 63); a zero d writes a zero block.
  s = clamp(ceil(group_absmax / (31 * d)), 0, 127) for each 16-value group (0 for an all-zero one, which zeroes
      its values; the ceil keeps the group's largest value inside the +-31/32 codes).
  q = clamp(round(x / (d * s)) + 32, 0, 63).
With --imatrix (llama.cpp's .imatrix, one importance per input value - a vector of n_in, reused for every row) d and
the s's are picked over a small candidate sweep (block absmax scaled by 0.80 .. 1.05) to minimise the
importance-weighted squared error sum_j w_j (x_j - d s (q_j - 32))^2.  This is the engine's own recipe, not a
bit-match of llama-quantize's: the quality judgement is the KL loop's (tools/maya_quant), and --self-test checks the
error instead.

Everything not selected is copied verbatim: the metadata KVs byte-identically, the other tensors byte-identically,
alignment honoured, the tensor directory's offsets recomputed for the smaller data section.  The output is a normal
GGUF - no engine switch is needed to read it (the switch only picks the faster kernel).  Small self-test scratch
goes under scratch/ (default ./scratch/requant_q6k_self, removed on PASS).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import BLOCK_GEOMETRY, GGUFFile  # noqa: E402

T_Q6_K = 14
SRC_TYPES = ("Q8_0", "BF16", "F16", "F32")
DEFAULT_MATCH = (r"(?:^|\.)blk\.\d+\.attn_", r"(?:^|\.)blk\.\d+\.ffn\.shared_experts\.",
                 r"(?:^|\.)output(\.weight)?$")   # (the GGUF's head is output.weight: pack_gguf.py maps it to head.weight)
ALIGN_DEFAULT = 32
CHUNK = 64 << 20


# ------------------------------------------------------------------ F16 bits both ways (f16_bits.hpp's rules)
def f32_from_f16(bits: np.ndarray) -> np.ndarray:
    """Exact FP16 -> FP32 for every pattern: normals, subnormals, zeros, inf, NaN."""
    b = np.asarray(bits, dtype=np.uint16).astype(np.uint32)
    sign = (b & 0x8000) << 16
    e = (b >> 10) & 0x1F
    m = b & 0x3FF
    # subnormals: value = m * 2^-24; normalise by shifting the leading bit to 0x400 (m > 0: at most 10 shifts)
    mm, sh = m.copy(), np.zeros_like(m)
    for _ in range(10):
        need = (mm & 0x400) == 0
        mm = np.where(need, mm << 1, mm)
        sh = np.where(need, sh + 1, sh)
    sub = np.where(m == 0, sign, sign | ((113 - sh).astype(np.uint32) << 23) | ((mm & 0x3FF) << 13))
    out = np.where(e == 0, sub, np.where(e == 31, sign | 0x7F800000 | (m << 13),
                                         sign | ((e - 15 + 127) << 23) | (m << 13)))
    return out.astype(np.uint32).view(np.float32)


def f16_bits(x: np.ndarray) -> np.ndarray:
    """FP32 -> FP16 bits, round-to-nearest-even; inf/NaN stay, a finite overflow saturates to inf."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    sign = (u >> 16) & 0x8000
    rawe = (u >> 23) & 0xFF
    man = u & 0x7FFFFF
    e = rawe.astype(np.int64) - 127 + 15
    naninf = sign | 0x7C00 | np.where(man != 0, 0x200, 0).astype(np.uint32)
    h = sign | (np.clip(e, 1, 30).astype(np.uint32) << 10) | (man >> 13)
    rem = man & 0x1FFF
    h = h + ((rem > 0x1000) | ((rem == 0x1000) & ((h & 1) != 0))).astype(np.uint32)
    mm = (man | 0x800000).astype(np.uint64)
    sh = np.clip(14 - e, 1, 32).astype(np.uint64)
    base = (mm >> sh).astype(np.uint32)
    keep = (mm & ((np.uint64(1) << sh) - 1)).astype(np.uint64)
    half = np.uint64(1) << (sh - 1)
    base = base + ((keep > half) | ((keep == half) & ((base & 1) != 0))).astype(np.uint32)
    out = np.where(rawe == 0xFF, naninf,
                   np.where(e >= 31, sign | 0x7C00,
                            np.where(e > 0, h,
                                     np.where(e >= -10, sign | base, sign))))
    return out.astype(np.uint16)


# ------------------------------------------------------------------ the sources, flat to float32
def src_to_f32(type_name: str, raw: bytes, n: int) -> np.ndarray:
    if type_name == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(n).copy()
    if type_name == "F16":
        return f32_from_f16(np.frombuffer(raw, dtype="<u2")).reshape(n)
    if type_name == "BF16":
        u = np.frombuffer(raw, dtype="<u2")
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(n).copy()
    if type_name == "Q8_0":
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = f32_from_f16(b[:, :2].view(np.uint16)[:, 0])
        q = b[:, 2:].view(np.int8).astype(np.float32)
        return (d[:, None] * q).reshape(n)
    raise ValueError(f"not a dense source type: {type_name}")


# ------------------------------------------------------------------ the Q6_K recipe, both directions
def _quant_once(xb, tmp, amax_c):
    d16 = f16_bits(amax_c / 63.0)
    db = f32_from_f16(d16)
    live = db > 0.0
    # The codes run -32 .. +31 around zero, so a group's scale must cover its absmax at code 31: the scale is
    # ceil(group_absmax / (31 d)) - never below that (clipping is worse than a coarser step), zero where the group
    # is, and int8-clamped after that (which can only bite a group 127 * 31 d above the rest, i.e. not one)
    need = tmp / np.where(live[:, None], 31.0 * db[:, None], np.inf)
    sc = np.clip(np.ceil(np.where(tmp > 0.0, need, 0.0)), -128.0, 127.0)
    sc = np.where(live[:, None], sc, 0.0).astype(np.int8)
    den = db[:, None] * sc.astype(np.float32)              # (nb, 16)
    g = np.repeat(den, 16, axis=1)                         # (nb, 256)
    q = np.where(g != 0.0, np.clip(np.round(xb / np.where(g != 0.0, g, 1.0)) + 32.0, 0.0, 63.0), 32.0)
    return d16, db, sc, q.astype(np.uint8)


def _pack_q6_k(nb, d16, sc, q):
    v = np.arange(256)
    h, rem = v // 128, v % 128
    qt, l = rem // 32, rem % 32
    ql_idx, qh_idx = h * 64 + (qt & 1) * 32 + l, h * 32 + l
    lo = (q & 15).astype(np.uint16) << (4 * (qt >> 1))[None, :].astype(np.uint16)
    hi = ((q >> 4) & 3).astype(np.uint16) << (2 * qt)[None, :].astype(np.uint16)
    ql = np.zeros((nb, 128), dtype=np.uint16)
    qh = np.zeros((nb, 64), dtype=np.uint16)
    rows = (np.arange(nb, dtype=np.int64)[:, None] * np.ones((1, 256), dtype=np.int64)).reshape(-1)
    np.add.at(ql.reshape(-1), rows * 128 + np.broadcast_to(ql_idx, (nb, 256)).reshape(-1), lo.reshape(-1).astype(np.int64))
    np.add.at(qh.reshape(-1), rows * 64 + np.broadcast_to(qh_idx, (nb, 256)).reshape(-1), hi.reshape(-1).astype(np.int64))
    out = np.zeros((nb, 210), dtype=np.uint8)
    out[:, 0:128] = ql.astype(np.uint8)
    out[:, 128:192] = qh.astype(np.uint8)
    out[:, 192:208] = sc.view(np.uint8)
    out[:, 208:210] = d16.view(np.uint8).reshape(nb, 2)
    return out


def quantize_q6_k(x: np.ndarray, weights: np.ndarray | None = None) -> bytes:
    """flat float32 (a multiple of 256) -> ggml block_q6_K bytes, 210 a 256 values, the layout the engine decodes."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size % 256:
        raise ValueError(f"a Q6_K row needs a multiple of 256 values, got {x.size}")
    nb = x.size // 256
    xb = x.reshape(nb, 256)
    tmp = np.abs(xb).reshape(nb, 16, 16).max(axis=2)
    amax = tmp.max(axis=1)
    w = None
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if weights.size == x.size:
            w = weights.reshape(nb, 256)
        elif weights.size % 256 == 0 and x.size % weights.size == 0:
            # (a per-input-value imatrix: length n_in, the same importance for every row)
            w = np.tile(weights.reshape(1, -1), (x.size // weights.size, 1)).reshape(nb, 256)
        else:
            raise ValueError("the imatrix needs one weight per input value (n_in) or per value of the matrix")
    best = None
    for c in ([1.0] if w is None else [1.05, 1.0, 0.95, 0.9, 0.85, 0.8]):
        d16, db, sc, q = _quant_once(xb, tmp, amax * np.float32(c))
        if w is None:
            best = (d16, sc, q)
            break
        dq = (db[:, None, None] * sc.astype(np.float32)[:, :, None]
              * (q.astype(np.float32) - 32).reshape(nb, 16, 16)).reshape(nb, 256)
        err = (w * (xb - dq) * (xb - dq)).sum(axis=1)
        if best is None:
            best = (d16, sc, q, err)
        else:
            take = err < best[3]
            d0, s0, q0, e0 = best
            best = (np.where(take, d16, d0), np.where(take[:, None], sc, s0),
                    np.where(take[:, None], q, q0), np.where(take, err, e0))
    return _pack_q6_k(nb, *best[:3]).tobytes()


def dequant_q6_k(raw: bytes) -> np.ndarray:
    """The contract back, as ds4_q6k.cuh's q6k_values: (d * scale) * (q - 32)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    nb = b.shape[0]
    d = f32_from_f16(b[:, 208:210].view(np.uint16)[:, 0])
    ql, qh = b[:, 0:128], b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    y = np.zeros((nb, 256), dtype=np.float32)
    idx = np.arange(16)
    for hv in (0, 1):
        for t in (0, 1, 2, 3):
            for s16 in (0, 1):
                base = hv * 128 + t * 32 + s16 * 16
                by = ql[:, hv * 64 + (t & 1) * 32 + s16 * 16 + idx]
                lo = ((by >> (4 * (t >> 1))) & 15).astype(np.float32)
                hi = ((qh[:, hv * 32 + s16 * 16 + idx] >> (2 * t)) & 3).astype(np.float32)
                y[:, base:base + 16] = (d * sc[:, hv * 8 + t * 2 + s16])[:, None] * (lo + hi * 16.0 - 32.0)
    return y.reshape(-1)


# ------------------------------------------------------------------ imatrix files (llama.cpp format)
def read_imatrix(path: pathlib.Path) -> dict[str, np.ndarray]:
    with path.open("rb") as fh:
        (magic,) = struct.unpack("<I", fh.read(4))
        if magic != 0x54414D49:   # "IMAT"
            raise ValueError(f"{path.name}: not an imatrix file (magic {magic:#x})")
        (n,) = struct.unpack("<I", fh.read(4))
        out: dict[str, np.ndarray] = {}
        for _ in range(n):
            (nl,) = struct.unpack("<Q", fh.read(8))
            name = fh.read(nl).decode("utf-8")
            (ne,) = struct.unpack("<I", fh.read(4))
            out[name] = np.frombuffer(fh.read(4 * ne), dtype="<f4").astype(np.float32).copy()
        return out


# ------------------------------------------------------------------ GGUF helpers
def elem_bytes(type_name: str, n: int) -> int:
    be, bb = BLOCK_GEOMETRY[type_name]
    if n % be:
        raise ValueError(f"{n} values are no whole {type_name} blocks")
    return n // be * bb


def _skip_str(fh) -> None:
    (n,) = struct.unpack("<Q", fh.read(8))
    fh.seek(n, 1)


_VALUE_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(fh) -> None:
    (t,) = struct.unpack("<I", fh.read(4))
    if t == 8:
        _skip_str(fh)
        return
    if t == 9:
        (et,) = struct.unpack("<I", fh.read(4))
        (count,) = struct.unpack("<Q", fh.read(8))
        if et == 8:
            for _ in range(count):
                _skip_str(fh)
            return
        if et not in _VALUE_BYTES:
            raise ValueError(f"array of arrays (element type {et}) is not a metadata value this copy can size")
        fh.seek(_VALUE_BYTES[et] * count, 1)
        return
    if t not in _VALUE_BYTES:
        raise ValueError(f"unknown metadata value type {t}")
    fh.seek(_VALUE_BYTES[t], 1)


def metadata_bytes(path: pathlib.Path, g: GGUFFile) -> bytes:
    """The metadata KVs' exact bytes (the reader parses but keeps no types; a copy keeps every byte).

    The walk follows the header's n_kv, never len(g.metadata): a dict merges duplicate keys, and counting the
    KVs by the dict would copy a truncated region while the directory still named every tensor - a GGUF whose
    tensor-info bytes start inside a KV value.  A count that does not match the parsed dict, an array of
    arrays or an unknown type all raise here - the caller resolves the slice before any output is opened."""
    hdr = 4 + 4 + 8 + 8
    with path.open("rb") as fh:
        fh.seek(16)   # (magic 4 + version 4 + n_tensors 8: the header's n_kv)
        (n_kv,) = struct.unpack("<Q", fh.read(8))
        if n_kv != len(g.metadata):
            raise ValueError(f"{path.name}: the header counts {n_kv} metadata KVs, the reader kept "
                             f"{len(g.metadata)} - duplicate keys? refusing to rewrite")
        fh.seek(hdr)
        for _ in range(n_kv):
            _skip_str(fh)
            _skip_value(fh)
        end = fh.tell()
    with path.open("rb") as fh:
        fh.seek(hdr)
        return fh.read(end - hdr)


# ------------------------------------------------------------------ the rewrite
def requant(src: pathlib.Path, dst: pathlib.Path, matches: list[re.Pattern], imtx: dict | None, dry: bool) -> int:
    g = GGUFFile(src)
    align = g.alignment or ALIGN_DEFAULT
    sel, names = [], set()
    for t in g.tensors:
        if t.type_name in SRC_TYPES and any(p.search(t.name) for p in matches):
            sel.append(t)
            names.add(t.name)
    print(f"{src.name}: {len(sel)} of {len(g.tensors)} tensors match ({sum(t.elements for t in sel)} values)")
    if not sel:
        print("no tensor of Q8_0/BF16/F16/F32 matched - nothing to requantize")
        return 0
    if dry:
        for t in sel:
            print(f"  {t.name} {t.type_name} {t.shape} -> Q6_K "
                  f"{elem_bytes('Q6_K', t.elements) / elem_bytes(t.type_name, t.elements):.3f}x bytes"
                  + ("" if imtx is None or t.name not in imtx else "  (imatrix)"))
        return 0

    offs, off = {}, 0
    for t in g.tensors:
        offs[t.name] = off
        size = elem_bytes("Q6_K", t.elements) if t.name in names else elem_bytes(t.type_name, t.elements)
        off = (off + size + align - 1) // align * align

    # (the metadata slice resolved before dst is opened: a bad KV count or an unsizable value raises with no
    #  partial output left behind)
    meta = metadata_bytes(src, g)

    # (every imatrix entry a selected tensor will use, checked before any write too: quantize_q6_k takes one
    #  importance per value, or one per input value when that is a whole number of 256-value blocks; an entry
    #  of another length used to be skipped in silence - the tensor requantized unweighted, no note - or to
    #  surface as quantize_q6_k's own ValueError mid-write)
    if imtx is not None:
        for t in sel:
            if t.name not in imtx:
                continue
            ne = imtx[t.name].size
            if ne != t.elements and not (ne % 256 == 0 and t.elements % ne == 0):
                raise ValueError(f"{t.name}: the imatrix entry has {ne} values - needs one per value "
                                 f"({t.elements}) or one per input value as a whole number of 256-value "
                                 f"blocks (this tensor's n_in is {t.shape[0]})")

    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<I", 0x46554747))
        fout.write(struct.pack("<I", g.version))
        fout.write(struct.pack("<Q", len(g.tensors)))
        fout.write(struct.pack("<Q", len(g.metadata)))
        fout.write(meta)
        for t in g.tensors:
            fout.write(struct.pack("<Q", len(t.name)) + t.name.encode("utf-8"))
            fout.write(struct.pack("<I", len(t.shape)))
            fout.write(struct.pack(f"<{len(t.shape)}Q", *t.shape))
            fout.write(struct.pack("<IQ", T_Q6_K if t.name in names else t.type_id, offs[t.name]))
        start = fout.tell() + (-fout.tell()) % align
        fout.write(b"\0" * (start - fout.tell()))
        pos = 0
        for t in g.tensors:
            fin.seek(g.data_start + t.offset)
            if t.name not in names:
                left = elem_bytes(t.type_name, t.elements)
                while left:
                    b = fin.read(min(CHUNK, left))
                    if not b:
                        raise ValueError(f"{src.name}: ends inside {t.name}")
                    fout.write(b)
                    left -= len(b)
                pos += elem_bytes(t.type_name, t.elements)
            else:
                size = elem_bytes(t.type_name, t.elements)
                x = src_to_f32(t.type_name, fin.read(size), t.elements)
                # (length validated before the write: an entry is passed exactly when quantize_q6_k can take it)
                w = imtx[t.name] if imtx is not None and t.name in imtx else None
                new = quantize_q6_k(x, w)
                assert len(new) == elem_bytes("Q6_K", t.elements)
                fout.write(new)
                pos += len(new)
            pad = (-pos) % align
            fout.write(b"\0" * pad)
            pos += pad
    old, new = src.stat().st_size, dst.stat().st_size
    print(f"{dst.name}: {old / 2**30:.2f} GiB -> {new / 2**30:.2f} GiB ({(old - new) / 2**20:.0f} MiB saved)")
    return 0


# ------------------------------------------------------------------ self-test
class _TinyWriter:
    """Enough GGUF v3 for the self-test's model: string / u32 / string-array metadata, Q8_0 and BF16 tensors."""

    def __init__(self):
        self.kvs: list[bytes] = []
        self.items: list[tuple[str, list[int], int, bytes]] = []

    def meta(self, key, value, type_name=None):
        out = struct.pack("<Q", len(key)) + key.encode("utf-8")
        if type_name == "array:string":
            out += struct.pack("<II", 9, 8) + struct.pack("<Q", len(value))
            for s in value:
                out += struct.pack("<Q", len(s)) + s.encode("utf-8")
        elif type_name == "u32":
            out += struct.pack("<I", 4) + struct.pack("<I", value)
        else:
            b = value.encode("utf-8")
            out += struct.pack("<I", 8) + struct.pack("<Q", len(b)) + b
        self.kvs.append(out)

    def q8(self, name, a):
        f = np.ascontiguousarray(a).reshape(-1, 32).astype(np.float32)
        d = np.abs(f).max(axis=1) / 127.0
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(f * inv[:, None]), -127, 127).astype(np.int8)
        blk = np.empty((f.shape[0], 34), dtype=np.uint8)
        blk[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
        blk[:, 2:] = q.view(np.uint8)
        self.items.append((name, list(reversed(a.shape)), 8, blk.tobytes()))

    def bf16(self, name, a):
        u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
        r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        self.items.append((name, list(reversed(a.shape)), 30, r.tobytes()))

    def write(self, path: pathlib.Path, align=32):
        body = bytearray(struct.pack("<I", 0x46554747) + struct.pack("<I", 3))
        body += struct.pack("<Q", len(self.items)) + struct.pack("<Q", len(self.kvs))
        for kv in self.kvs:
            body += kv
        off = 0
        for name, shape, typ, data in self.items:
            body += struct.pack("<Q", len(name)) + name.encode("utf-8")
            body += struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
            body += struct.pack("<IQ", typ, off)
            off = (off + len(data) + align - 1) // align * align
        body += b"\0" * ((-len(body)) % align)
        for _n, _s, _t, data in self.items:
            body += data
            body += b"\0" * ((-len(data)) % align)
        path.write_bytes(bytes(body))


def self_test(out_dir: pathlib.Path) -> int:
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    k, n = 512, 16
    a = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    b = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    c = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    src = out_dir / "self-src.gguf"
    w = _TinyWriter()
    w.meta("general.architecture", "testarch")
    w.meta("testarch.block_count", 4, "u32")
    w.meta("testarch.tokens", ["a", "b"], "array:string")
    w.q8("blk.0.ffn.shared_experts.w1.weight", a)
    w.bf16("blk.1.attn_q_b.weight", b)
    w.q8("blk.0.ffn_gate_exps.weight", c)     # (routed: no match)
    w.bf16("token_embd.weight", b)            # (no match by the default patterns)
    w.bf16("output.weight", b)                # (the head: matches)
    w.write(src)

    ok = True
    dst = out_dir / "self-q6k.gguf"
    if requant(src, dst, [re.compile(p) for p in DEFAULT_MATCH], None, False):
        return 1
    g = GGUFFile(dst)
    by = {t.name: t for t in g.tensors}
    if g.metadata.get("general.architecture") != "testarch" or g.metadata.get("testarch.block_count") != 4 \
            or g.metadata.get("testarch.tokens") != ["a", "b"]:
        print("  FAIL: metadata did not survive")
        ok = False
    got_types = {t.name: t.type_name for t in g.tensors}
    if got_types["blk.0.ffn.shared_experts.w1.weight"] != "Q6_K" or got_types["blk.1.attn_q_b.weight"] != "Q6_K" \
            or got_types["blk.0.ffn_gate_exps.weight"] != "Q8_0" or got_types["token_embd.weight"] != "BF16" \
            or got_types["output.weight"] != "Q6_K":
        print(f"  FAIL: tensor types after the rewrite: {got_types}")
        ok = False
    with dst.open("rb") as fh, src.open("rb") as fs:
        gs = GGUFFile(src)
        bys = {t.name: t for t in gs.tensors}
        t = by["blk.0.ffn.shared_experts.w1.weight"]
        fh.seek(g.data_start + t.offset)
        raw = fh.read(elem_bytes("Q6_K", t.elements))
    got = dequant_q6_k(raw)
    err = np.abs(got - a.reshape(-1))
    rms = float(np.sqrt((err * err).mean()) / np.sqrt((a.astype(np.float64) ** 2).mean()))
    rel = float(err.max() / np.abs(a).max())
    print(f"  w1 requant: rms {100 * rms:.3f}% of rms, max {100 * rel:.2f}% of absmax")
    if not (rms < 0.05 and rel < 0.08):
        print("  FAIL: the requantized error is out of the Q6_K envelope")
        ok = False
    # the dequantizer is the decoder the kernels run: check a hand-decoded value against it through ggml's rule
    blk = np.frombuffer(raw[:210], dtype=np.uint8)
    d = f32_from_f16(np.array([blk[208] | blk[209] << 8], dtype=np.uint16))[0]
    sc0 = np.int8(blk[192])
    q0 = (blk[0] & 0xF) | ((blk[128] & 3) << 4)
    if abs((d * float(sc0)) * (q0 - 32) - got[0]) > 1e-9 * (abs(got[0]) + 1e-20):
        print("  FAIL: the dequantizer's first value does not follow (d * scale) * (q - 32)")
        ok = False
    # an unmatched tensor: byte-identical
    t = by["blk.0.ffn_gate_exps.weight"]
    with dst.open("rb") as fh:
        fh.seek(g.data_start + t.offset)
        kept = fh.read(elem_bytes("Q8_0", t.elements))
    with src.open("rb") as fh:
        fh.seek(gs.data_start + bys["blk.0.ffn_gate_exps.weight"].offset)
        orig = fh.read(elem_bytes("Q8_0", t.elements))
    if kept != orig:
        print("  FAIL: the unmatched tensor's bytes changed")
        ok = False
    # metadata bytes: the KVs' slice identical between the two files
    if metadata_bytes(src, gs) != metadata_bytes(dst, g):
        print("  FAIL: the metadata bytes changed")
        ok = False
    # the imatrix arm: ones everywhere must not hurt (and the file must parse)
    im = out_dir / "self.imatrix"
    with im.open("wb") as fh:
        fh.write(struct.pack("<I", 0x54414D49))
        fh.write(struct.pack("<I", 1))
        name = b"blk.1.attn_q_b.weight"
        fh.write(struct.pack("<Q", len(name)) + name)
        fh.write(struct.pack("<I", k))
        fh.write(np.ones(k, dtype=np.float32).tobytes())
    dst2 = out_dir / "self-q6k-im.gguf"
    if requant(src, dst2, [re.compile(p) for p in DEFAULT_MATCH], read_imatrix(im), False):
        return 1
    g2 = GGUFFile(dst2)
    t2 = {t.name: t for t in g2.tensors}["blk.1.attn_q_b.weight"]
    with dst2.open("rb") as fh:
        fh.seek(g2.data_start + t2.offset)
        got2 = dequant_q6_k(fh.read(elem_bytes("Q6_K", t2.elements)))
    err = np.abs(got2 - b.reshape(-1))
    rms = float(np.sqrt((err * err).mean()) / np.sqrt((b.astype(np.float64) ** 2).mean()))
    print(f"  imatrix arm: rms {100 * rms:.3f}% of rms")
    if rms >= 0.05:
        print("  FAIL: the imatrix arm is broken")
        ok = False
    # the engine's own decode order, on the device-test side, is pinned by tests/ds4_q6k_mmv_test.cpp
    print("SELF-TEST " + ("PASS" if ok else "FAIL"))
    if ok:
        shutil.rmtree(out_dir, ignore_errors=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", help="the source GGUF")
    ap.add_argument("--out", dest="dst", help="where to write the requantized GGUF")
    ap.add_argument("--match", action="append", default=None,
                    help="tensor-name regex to requantize (repeatable; default the attention, shared experts, output)")
    ap.add_argument("--imatrix", help="an importance file (llama.cpp .imatrix) for the scale search")
    ap.add_argument("--dry-run", action="store_true", help="list what would change, write nothing")
    ap.add_argument("--self-test", nargs="?", const="", metavar="SCRATCH",
                    help="build a small GGUF under scratch/, requantize it, check it")
    a = ap.parse_args()
    if a.self_test is not None:
        out = pathlib.Path(a.self_test) if a.self_test else ROOT / "scratch" / "requant_q6k_self"
        return self_test(out)
    if not a.src or not a.dst:
        ap.error("--in and --out (or --self-test)")
    pats = [re.compile(p) for p in (a.match or DEFAULT_MATCH)]
    return requant(pathlib.Path(a.src), pathlib.Path(a.dst), pats,
                   read_imatrix(pathlib.Path(a.imatrix)) if a.imatrix else None, a.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
