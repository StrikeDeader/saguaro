#!/usr/bin/env python3
"""tools/qwen4/engram_check.py - a PLE table GGUF against the loader's contract, header only: no engine, no GPU.

    python3 tools/qwen4/engram_check.py TABLE.gguf [--flash-next]   exit 0 = the loader would take it
    python3 tools/qwen4/engram_check.py --selftest [--dir DIR]      synthetic companions + refusals, no input needed

The engram-table-bf16 plan (PLAN-engram-table-bf16.md) swaps ONLY per_layer_token_embd.weight under a quant:
the engine reads the table from a GGUF of its own (--ple-gguf; without it the shard that holds the table is
found by name - generate.cpp:4316-4321), and a companion is any GGUF holding that one tensor in a type the
loader takes.  This checks a candidate companion the way PleTable::open does (engines/qfn/src/kernels/ngram.cpp:256-343),
using the repo's own GGUF v3 header reader (engines/qfn/tools/qfn_gguf_reader.py, as tools/qwen4/detok.py does) -
the header only, so a 41 GB file checks in a second and the table's bytes are never read:

  * a tensor named per_layer_token_embd.weight;
  * shape[0] == the row's width - 128 for Qwen4-35B-A3B (strata::geo::select(true), ngram.hpp:34,48),
    160 for Qwen3.8-Flash-Next (--flash-next); shape[1] = the rows;
  * the type is one the loader takes (IQ4_NL, Q4_0, Q5_0, Q5_1, Q8_0, BF16 - ngram.cpp:184-199; I8 only
    with strata.ple.format = f8_e4m3 / nvfp4x16 and a positive strata.ple.scale);
  * the size arithmetic (#865's overflow guard included): rows x the format's row bytes at that width,
    filling the file from data_start - a single-tensor file must fit EXACTLY (ngram.cpp:327-343; the
    "the file is longer than its table" case is a damaged or wrong file), a shard with other tensors must
    fit at its own offset.

What it cannot check (the loader checks the bytes; this reads the header): that the table's rows are the
table's rows.  For that the engine's own word is the load line ("PLE on, table N rows of PATH",
generate.cpp:6719) or ple_reader_test --gguf on a GPU-configured build.

The sizes the catalog pins (tools/qwen4/models.json: unsloth's engram/ folder, every quant's table shard)
are exactly 192 B of minimal header + rows x row bytes at the format's width - scratch/ple_dry's
catalog_check.py re-derives them; a file whose size is not that arithmetic is not a single table file.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "engines" / "qfn" / "tools"))
from qfn_gguf_reader import GGUFFile  # noqa: E402

TABLE = "per_layer_token_embd.weight"
# The loader's formats and their row bytes at a given width (ngram.cpp:184-199, ngram.hpp:49-54):
# block formats are (width // 32) * the block's bytes; F8_E4M3 one byte a value; NVFP4 width/2 + width/16.
FORMATS = {
    "IQ4_NL": lambda w: (w // 32) * 18,
    "Q4_0": lambda w: (w // 32) * 18,
    "Q5_0": lambda w: (w // 32) * 22,
    "Q5_1": lambda w: (w // 32) * 24,
    "Q8_0": lambda w: (w // 32) * 34,
    "BF16": lambda w: w * 2,
}
I8_FORMATS = {"f8_e4m3": lambda w: w, "nvfp4x16": lambda w: w // 2 + w // 16}


def check(path: pathlib.Path, width: int) -> tuple[bool, str]:
    """(ok, the line to print): True when PleTable::open would take the file, False with the refusal it gives."""
    try:
        g = GGUFFile(path)
    except Exception as e:                                   # not a GGUF, or a version this reader lacks
        return False, f"{path}: not a readable GGUF v3: {e}"
    found = [t for t in g.tensors if t.name == TABLE]
    if not found:
        return False, f"{path}: {TABLE} is not in the file (tensors: {[t.name for t in g.tensors][:4]})"
    t = found[0]
    if len(t.shape) != 2 or t.shape[0] != width:
        return False, (f"{path}: {TABLE} has shape {t.shape}, expected [{width}, rows] "
                       f"(shape[0] is the fast axis = the row's width)")
    rows = t.shape[1]
    fmt = t.type_name
    if fmt == "I8":
        marker = g.metadata.get("strata.ple.format")
        scale = g.metadata.get("strata.ple.scale")
        if marker not in I8_FORMATS:
            return False, f"{path}: the table is I8 without strata.ple.format = f8_e4m3 / nvfp4x16 (has {marker!r})"
        if not isinstance(scale, float) or not scale > 0.0:
            return False, f"{path}: the table is I8 ({marker}) without a positive strata.ple.scale (has {scale!r})"
        row_bytes = I8_FORMATS[marker](width)
        fmt = marker
    elif fmt in FORMATS:
        row_bytes = FORMATS[fmt](width)
    else:
        return False, (f"{path}: {TABLE} is {fmt}, not one of {', '.join(sorted(FORMATS))} "
                       f"or I8 marked f8_e4m3 / nvfp4x16")
    if rows > ((1 << 64) - 1) // row_bytes:                  # ngram.cpp:321-326: refuse, never wrap
        return False, f"{path}: the row count wraps the 64-bit size product"
    need = rows * row_bytes
    have = path.stat().st_size - g.data_start
    if t.offset > have or need > have - t.offset:
        return False, (f"{path}: PLE table size mismatch: {rows} rows x {row_bytes} B = {need} at offset "
                       f"{t.offset}, but the file holds {have} from data_start {g.data_start}")
    alone = len(g.tensors) == 1
    if alone and (t.offset != 0 or need != have):
        extra = "; the file is longer than its table" if have > need else "; the file is shorter than its table"
        return False, f"{path}: single-tensor file: the table must fill it exactly{extra} ({need} vs {have} B)"
    return True, (f"OK: {path.name}: {TABLE} [{width}, {rows}] {fmt}, {row_bytes} B a row, {need:,} B of table "
                  f"({need / (1 << 30):.2f} GiB), data_start {g.data_start}, "
                  f"{'fills the file exactly' if alone else f'fits at offset {t.offset} of {len(g.tensors)} tensors'}")


# ------------------------------------------------------------------ --selftest: synthetic companions and refusals
def _le(v: int, n: int) -> bytes:
    return v.to_bytes(n, "little")


def _gs(s: str) -> bytes:
    return _le(len(s), 8) + s.encode()


def _write(path: pathlib.Path, type_id: int, ne0: int, rows: int, row_bytes: int,
           name: str = TABLE, kv: list | None = None, claimed_rows: int | None = None) -> None:
    """A minimal single-tensor GGUF v3 (the layout ple_reader_test.cpp's write_format_table uses); the negatives
    lie on purpose: the width, the row count, the type, the name."""
    kv = kv if kv is not None else [("general.architecture", "string", "strata-ple")]
    head = b"GGUF" + _le(3, 4) + _le(1, 8) + _le(len(kv), 8)
    for k, ty, v in kv:
        head += _gs(k) + _le({"string": 8, "f32": 6}[ty], 4)
        head += _gs(v) if ty == "string" else struct.pack("<f", v)
    head += _gs(name) + _le(2, 4) + _le(ne0, 8) + _le(claimed_rows if claimed_rows is not None else rows, 8)
    head += _le(type_id, 4) + _le(0, 8)
    head += b"\0" * (-len(head) % 32)
    data = bytes(((i * 2654435761 + b * 97) >> 7) & 0xFF for i in range(rows) for b in range(row_bytes))
    path.write_bytes(head + data)


def selftest(directory: pathlib.Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    rows = 512
    cases: list[tuple[str, bool, pathlib.Path]] = []
    for type_id, fmt, rb in ((20, "IQ4_NL", 72), (8, "Q8_0", 136), (30, "BF16", 256)):
        p = directory / f"engram_check-selftest-{fmt}.gguf"
        _write(p, type_id, 128, rows, rb)
        cases.append((f"{fmt} companion at Qwen4's 128 width", True, p))
    p = directory / "engram_check-selftest-FP8.gguf"
    _write(p, 24, 128, rows, 128, kv=[("general.architecture", "string", "strata-ple"),
                                      ("strata.ple.format", "string", "f8_e4m3"),
                                      ("strata.ple.scale", "f32", 0.75)])
    cases.append(("I8 marked f8_e4m3 with a scale", True, p))
    p = directory / "engram_check-selftest-FP8-noscale.gguf"
    _write(p, 24, 128, rows, 128, kv=[("strata.ple.format", "string", "f8_e4m3")])
    cases.append(("I8 marked f8_e4m3 without a scale", False, p))
    p = directory / "engram_check-selftest-160wide.gguf"
    _write(p, 30, 160, rows, 320)
    cases.append(("Flash-Next's 160-wide table (refused at Qwen4's geometry)", False, p))
    p = directory / "engram_check-selftest-short.gguf"
    _write(p, 30, 128, rows - 1, 256, claimed_rows=rows)
    cases.append(("one row short of its header (a single-tensor file must fill exactly)", False, p))
    p = directory / "engram_check-selftest-F32.gguf"
    _write(p, 0, 128, rows, 512)
    cases.append(("a type the loader does not take (F32)", False, p))
    p = directory / "engram_check-selftest-name.gguf"
    _write(p, 30, 128, rows, 256, name="token_embd.weight")
    cases.append(("another tensor's name", False, p))
    fail = 0
    for what, must_pass, p in cases:
        ok, msg = check(p, 128)
        good = ok == must_pass
        fail += not good
        print(f"  {'OK ' if good else 'BAD'} [{('pass' if must_pass else 'refuse'):6s}] {what}: {msg}")
        p.unlink(missing_ok=True)
    print(f"\n{'selftest passed' if not fail else 'SELFTEST FAILED'}: {len(cases) - fail}/{len(cases)} cases")
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="a PLE table GGUF against PleTable::open's contract, header only")
    ap.add_argument("file", nargs="?", type=pathlib.Path, help="the table GGUF to check")
    ap.add_argument("--flash-next", action="store_true", help="check at 160 wide (Qwen3.8-Flash-Next's geometry)")
    ap.add_argument("--selftest", action="store_true", help="run against synthetic companions and refusals")
    ap.add_argument("--dir", type=pathlib.Path, default=None, help="--selftest's files (default: a temp folder)")
    a = ap.parse_args()
    if a.selftest:
        if a.dir is not None:
            return selftest(a.dir)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            return selftest(pathlib.Path(td))
    if a.file is None:
        ap.error("a file to check, or --selftest")
    ok, msg = check(a.file, 160 if a.flash_next else 128)
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())