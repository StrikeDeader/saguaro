"""GLD1: the Muse Glimmer golden file format. Little endian: "GLD1", u32 count, then per record u32 name length,
name, u32 dtype (0 f32, 1 i32), u32 ndim, u64 dims[ndim] (numpy order, row-major), the data. Same record layout as
NemoChonk's NCG1 (tools/nemochonk/ncg.py) under its own magic so the two fixture families never mix."""
from __future__ import annotations

import mmap
import pathlib
import struct

import numpy as np

_DT = {0: np.float32, 1: np.int32}


def read(path) -> dict:
    with open(path, "rb") as fh:          # mapped, not read: a 3072-token golden is ~10 GB
        b = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    if b[:4] != b"GLD1":
        raise ValueError(f"{path}: not a GLD1 file")
    (n,) = struct.unpack_from("<I", b, 4)
    pos, out = 8, {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", b, pos)
        name = b[pos + 4:pos + 4 + ln].decode()
        pos += 4 + ln
        dt, nd = struct.unpack_from("<II", b, pos)
        dims = struct.unpack_from(f"<{nd}Q", b, pos + 8)
        pos += 8 + 8 * nd
        cnt = int(np.prod(dims)) if nd else 1
        out[name] = np.frombuffer(b, dtype=_DT[dt], count=cnt, offset=pos).reshape(dims).copy()
        pos += 4 * cnt
    b.close()
    return out


def write(path, recs: dict) -> pathlib.Path:
    path = pathlib.Path(path)
    with path.open("wb") as fh:
        fh.write(b"GLD1" + struct.pack("<I", len(recs)))
        for name in sorted(recs):
            a = np.ascontiguousarray(recs[name])
            dt = 1 if a.dtype.kind in "iu" else 0
            nb = name.encode()
            fh.write(struct.pack("<I", len(nb)) + nb + struct.pack("<II", dt, a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape))
            fh.write(a.astype("<i4" if dt else "<f4").tobytes())
    return path
