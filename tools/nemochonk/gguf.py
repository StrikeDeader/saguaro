"""GGUF v3 read/write for the NemoChonk fixtures: typed metadata kept as written, tensors as raw bytes, the
writer streams so a real-weight slice never sits in memory whole."""
from __future__ import annotations

import dataclasses
import pathlib
import struct
import zlib
from typing import Callable, Union

import numpy as np

MAGIC = 0x46554747
TYPE_IDS = {"F32": 0, "F16": 1, "Q8_0": 8, "I8": 24, "I16": 25, "I32": 26, "BF16": 30, "MXFP4": 39,
            "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19,
            "IQ4_NL": 20, "IQ3_S": 21, "IQ2_S": 22, "IQ4_XS": 23, "IQ1_M": 29, "Q2_K": 10, "Q3_K": 11}
TYPE_NAMES = {v: k for k, v in TYPE_IDS.items()}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4),
         "Q8_0": (32, 34), "MXFP4": (32, 17), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
         "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
         "IQ3_XXS": (256, 98), "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110),
         "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56)}

_META = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6, "bool": 7, "string": 8,
         "array": 9, "u64": 10, "i64": 11, "f64": 12}
_META_NAMES = {v: k for k, v in _META.items()}
_FMT = {"u8": "B", "i8": "b", "u16": "H", "i16": "h", "u32": "I", "i32": "i", "f32": "f", "bool": "?",
        "u64": "Q", "i64": "q", "f64": "d"}


def nbytes(type_name: str, shape) -> int:
    be, bb = BLOCK[type_name]
    n = int(np.prod(shape))
    if n % be:
        raise ValueError(f"{type_name}: {n} elements is not a whole number of {be}-blocks")
    return n // be * bb


@dataclasses.dataclass
class Tensor:
    name: str
    shape: list           # GGUF order: dim 0 varies fastest
    type_name: str
    offset: int = 0       # reader: offset in the data section
    data: Union[bytes, Callable[[], bytes], None] = None   # writer: bytes or a loader

    @property
    def nbytes(self) -> int:
        return nbytes(self.type_name, self.shape)


class Reader:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.meta: dict[str, tuple[str, object]] = {}
        self.tensors: dict[str, Tensor] = {}
        with self.path.open("rb") as fh:
            magic, ver, nt, nkv = struct.unpack("<IIQQ", fh.read(24))
            if magic != MAGIC or ver != 3:
                raise ValueError(f"{self.path}: not a GGUF v3 file")
            for _ in range(nkv):
                k = self._str(fh)
                self.meta[k] = self._value(fh)
            for _ in range(nt):
                name = self._str(fh)
                (nd,) = struct.unpack("<I", fh.read(4))
                shape = list(struct.unpack(f"<{nd}Q", fh.read(8 * nd)))
                while len(shape) > 1 and shape[-1] == 1:   # converters pad dims to 4 with trailing 1s
                    shape.pop()
                tid, off = struct.unpack("<IQ", fh.read(12))
                self.tensors[name] = Tensor(name, shape, TYPE_NAMES.get(tid, f"type{tid}"), off)
            align = self.meta.get("general.alignment", ("u32", 32))[1]
            self.data_start = (fh.tell() + align - 1) // align * align

    @staticmethod
    def _str(fh) -> str:
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n).decode("utf-8")

    def _value(self, fh):
        (t,) = struct.unpack("<I", fh.read(4))
        tn = _META_NAMES[t]
        if tn == "string":
            return ("string", self._str(fh))
        if tn == "array":
            (et,) = struct.unpack("<I", fh.read(4))
            (n,) = struct.unpack("<Q", fh.read(8))
            en = _META_NAMES[et]
            if en == "string":
                return ("array:string", [self._str(fh) for _ in range(n)])
            sz = struct.calcsize("<" + _FMT[en])
            return ("array:" + en, list(struct.unpack(f"<{n}{_FMT[en]}", fh.read(sz * n))))
        sz = struct.calcsize("<" + _FMT[tn])
        return (tn, struct.unpack("<" + _FMT[tn], fh.read(sz))[0])

    def value(self, key, default=None):
        v = self.meta.get(key)
        return default if v is None else v[1]

    def raw(self, name: str) -> bytes:
        t = self.tensors[name]
        with self.path.open("rb") as fh:
            fh.seek(self.data_start + t.offset)
            return fh.read(t.nbytes)

    def loader(self, name: str) -> Callable[[], bytes]:
        return lambda: self.raw(name)


class Writer:
    def __init__(self, alignment: int = 32):
        self.alignment = alignment
        self.meta: dict[str, tuple[str, object]] = {}
        self.tensors: list[Tensor] = []

    def add(self, key: str, value, type_name: str) -> None:
        self.meta[key] = (type_name, value)

    def add_tensor(self, name: str, shape, type_name: str, data) -> None:
        t = Tensor(name, [int(s) for s in shape], type_name, data=data)
        if isinstance(data, (bytes, bytearray, memoryview)) and len(data) != t.nbytes:
            raise ValueError(f"{name}: {len(data)} bytes, {type_name}{t.shape} needs {t.nbytes}")
        self.tensors.append(t)

    @staticmethod
    def _scalar(tn: str, v) -> bytes:
        if tn == "string":
            b = v.encode("utf-8")
            return struct.pack("<Q", len(b)) + b
        return struct.pack("<" + _FMT[tn], v)

    def _kv(self, k: str, tn: str, v) -> bytes:
        out = self._scalar("string", k)
        if tn.startswith("array:"):
            en = tn.split(":", 1)[1]
            out += struct.pack("<IIQ", _META["array"], _META[en], len(v))
            if en == "string":
                out += b"".join(self._scalar("string", x) for x in v)
            else:
                out += struct.pack(f"<{len(v)}{_FMT[en]}", *v)
            return out
        return out + struct.pack("<I", _META[tn]) + self._scalar(tn, v)

    def write(self, path) -> pathlib.Path:
        path = pathlib.Path(path)
        a = self.alignment
        head = bytearray(struct.pack("<IIQQ", MAGIC, 3, len(self.tensors), len(self.meta)))
        for k, (tn, v) in self.meta.items():
            head += self._kv(k, tn, v)
        off = 0
        for t in self.tensors:
            head += self._scalar("string", t.name)
            head += struct.pack("<I", len(t.shape)) + struct.pack(f"<{len(t.shape)}Q", *t.shape)
            head += struct.pack("<IQ", TYPE_IDS[t.type_name], off)
            off += (t.nbytes + a - 1) // a * a
        head += b"\0" * ((-len(head)) % a)
        tmp = path.with_name(path.name + ".part")
        with tmp.open("wb") as fh:
            fh.write(head)
            for t in self.tensors:
                data = t.data() if callable(t.data) else t.data
                if len(data) != t.nbytes:
                    raise ValueError(f"{t.name}: {len(data)} bytes, needs {t.nbytes}")
                fh.write(data)
                fh.write(b"\0" * ((-len(data)) % a))
        tmp.replace(path)
        return path


# ---- encodings (bit-exact with ggml's reference rows)
def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    nan = (u & 0x7fffffff) > 0x7f800000
    r = ((u + (0x7fff + ((u >> 16) & 1))) >> 16).astype(np.uint16)
    return np.where(nan, ((u >> 16) | 64).astype(np.uint16), r)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return (f32_to_bf16_bits(x).astype(np.uint32) << 16).view(np.float32)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def e8m0_half(e: np.ndarray) -> np.ndarray:
    """ggml's GGML_E8M0_TO_FP32_HALF: 2^(e-128), the scale for the doubled kvalues."""
    e = np.asarray(e, dtype=np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).astype(np.uint32)
    return bits.view(np.float32)


def mxfp4_from_codes(codes: np.ndarray, exps: np.ndarray) -> bytes:
    """codes (..., n) uint8 in 0..15 (ggml kvalues order), exps (..., n/32) uint8 E8M0 -> ggml block_mxfp4 rows."""
    c = np.asarray(codes, dtype=np.uint8).reshape(-1, 32)
    e = np.asarray(exps, dtype=np.uint8).reshape(-1, 1)
    qs = (c[:, :16] | (c[:, 16:] << 4)).astype(np.uint8)
    return np.concatenate([e, qs], axis=1).tobytes()


def mxfp4_decode(raw: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
    d = e8m0_half(b[:, 0])[:, None]
    lo, hi = b[:, 1:] & 15, b[:, 1:] >> 4
    v = np.concatenate([KVALUES_MXFP4[lo], KVALUES_MXFP4[hi]], axis=1) * d
    return v.reshape(-1)[:n].astype(np.float32)


def q8_0_encode(x: np.ndarray) -> bytes:
    """quantize_row_q8_0_ref."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    idv = np.where(d != 0, np.float32(1.0) / np.where(d != 0, d, 1), 0).astype(np.float32)
    q = np.trunc(x * idv[:, None] + np.copysign(np.float32(0.5), x * idv[:, None])).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q8_0_act(x: np.ndarray) -> np.ndarray:
    """quantize_row_q8_0 as ggml-cpu runs it on activations (x86 AVX: id = 127/amax, ties to even; ARM NEON
    computes 1/(amax/127), a possible 1-ulp difference), then dequantized; differs from q8_0_encode (the _ref quantizer,
    ties away) on exact .5 ties."""
    x = np.asarray(x, dtype=np.float32)
    b = x.reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    dh = (amax / np.float32(127)).astype(np.float16).astype(np.float32)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        q = np.rint(b * (np.float32(127) / amax)[:, None])
    q = np.where(dh[:, None] != 0, q, 0)            # an fp16 scale of 0 zeroes the block whatever the codes
    return (q * dh[:, None]).astype(np.float32).reshape(x.shape)


def q8_K_act(x: np.ndarray) -> np.ndarray:
    """quantize_row_q8_K_ref (x86's quantize_row_q8_K) on activations, then dequantized: per 256 values the
    first largest |x| gives max, iscale = -127/max, code = min(127, round-to-even(iscale * x)), d = 1/iscale."""
    x = np.asarray(x, dtype=np.float32)
    b = x.reshape(-1, 256)
    mx = b[np.arange(b.shape[0]), np.abs(b).argmax(axis=1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        iscale = np.float32(-127.0) / mx
        q = np.nan_to_num(np.minimum(np.rint(b * iscale[:, None]), 127))
        d = np.float32(1.0) / iscale
    q = np.where(mx[:, None] != 0, q, 0).astype(np.int32).astype(np.float32)   # int codes: no -0.0
    d = np.where(mx != 0, d, 0).astype(np.float32)
    return (d[:, None] * q).astype(np.float32).reshape(x.shape)


def q2_k_decode(raw: bytes, n: int) -> np.ndarray:
    """dequantize_row_q2_K: 84-byte blocks of scales[16], qs[64], f16 d, f16 dmin; value v of a block =
    d*(sc&15)*code - dmin*(sc>>4), sc = scales[v // 16], code = 2 bits of qs[32*(v//128) + v%32] at 2*((v//32)%4)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84)
    d = b[:, 80:82].copy().view(np.float16).astype(np.float32)
    dmin = b[:, 82:84].copy().view(np.float16).astype(np.float32)
    v = np.arange(256)
    sc = b[:, v // 16]
    q = (b[:, 16 + 32 * (v // 128) + v % 32] >> (2 * ((v // 32) % 4))) & 3
    dl = d * (sc & 15).astype(np.float32)
    ml = dmin * (sc >> 4).astype(np.float32)
    return (dl * q.astype(np.float32) - ml).astype(np.float32).reshape(-1)[:n]


def q8_0_decode(raw: bytes, n: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)[:n]


# the K-quant / IQ super-blocks' f16 scale(s) at their byte offsets (moe_cpu_lane_test's kq_weights' shape):
# a fixture weight of these types needs only to decode deterministically and finite, not to hold real
# values - the codes stay random bytes, the scales are set small and finite (Q6_K keeps d last)
KQ_SCALE_AT = {"Q4_K": (0, 2), "Q5_K": (0, 2), "Q6_K": (208,), "IQ4_XS": (0,)}


def kq_blocks(type_name: str, n: int, rng) -> bytes:
    """n values (a whole number of 256-blocks) as random super-blocks of type_name with the block's
    f16 scale(s) set small and finite - the deterministic-fixture stand-in for a real quantization."""
    if type_name not in KQ_SCALE_AT:
        raise ValueError(f"no fixture blocks for {type_name}")
    be, bb = BLOCK[type_name]
    if n % be:
        raise ValueError(f"{type_name}: {n} elements is not a whole number of {be}-blocks")
    out = bytearray(rng.integers(0, 256, size=(n // be) * bb, dtype=np.uint8).tobytes())
    for i in range(n // be):
        for o in KQ_SCALE_AT[type_name]:
            d = np.float16(np.float32(0.02) * np.float32(rng.uniform(-1.0, 1.0)))
            out[i * bb + o: i * bb + o + 2] = d.tobytes()
    return bytes(out)


def decode(type_name: str, raw: bytes, shape) -> np.ndarray:
    """Raw tensor bytes -> float32 array in numpy order (reversed GGUF shape)."""
    n = int(np.prod(shape))
    if type_name == "F32":
        v = np.frombuffer(raw, dtype="<f4", count=n).copy()
    elif type_name == "F16":
        v = np.frombuffer(raw, dtype="<f2", count=n).astype(np.float32)
    elif type_name == "BF16":
        v = bf16_bits_to_f32(np.frombuffer(raw, dtype="<u2", count=n))
    elif type_name == "MXFP4":
        v = mxfp4_decode(raw, n)
    elif type_name == "Q8_0":
        v = q8_0_decode(raw, n)
    elif type_name == "Q2_K":
        v = q2_k_decode(raw, n)
    elif type_name == "I32":
        return np.frombuffer(raw, dtype="<i4", count=n).reshape(list(reversed(shape))).copy()
    else:
        raise ValueError(f"no decoder for {type_name}")
    return v.reshape(list(reversed(shape)))


def fake_quant_bytes(type_name: str, shape, seed: int = 0) -> bytes:
    """Deterministic filler of a quant type's exact byte size (the BLOCK table above), for the mixed-type
    fixtures: a file's per-block expert type map and the sidecar's per-type offsets are what these prove,
    not values - value parity for the K-quant / IQ formats is F5's, against ggml's own rows
    (nemochonk_moe_ggml_test). Seeded by (type, seed) through a stable crc32 (Python's hash() is
    per-process), so the same fixture writes the same bytes every run."""
    be, bb = BLOCK[type_name]
    n = int(np.prod(shape))
    if n % be:
        raise ValueError(f"{type_name}: {n} elements is not a whole number of {be}-blocks")
    rng = np.random.default_rng([zlib.crc32(type_name.encode()) & 0xffffffff, seed & 0xffffffff])
    return rng.integers(0, 256, size=(n // be) * bb, dtype=np.uint8).tobytes()


def encode(type_name: str, x: np.ndarray) -> bytes:
    x = np.ascontiguousarray(x, dtype=np.float32)
    if type_name == "F32":
        return x.astype("<f4").tobytes()
    if type_name == "F16":
        return x.astype("<f2").tobytes()
    if type_name == "BF16":
        return f32_to_bf16_bits(x).astype("<u2").tobytes()
    if type_name == "Q8_0":
        return q8_0_encode(x)
    raise ValueError(f"no encoder for {type_name} (MXFP4 is written from codes: mxfp4_from_codes)")
