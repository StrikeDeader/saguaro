"""GL0.1b: gguf.py's q4_k_decode is bit-equal to llama.cpp's own dequantize_row_q4_K on the real 5-layer
slice's Q4_K tensors. The C helper (tools/glimmer/q4k_dequant_ref.c) links the CPU-only llama.cpp build's
libggml-base (GGML_API dequantize_row_q4_K, llama.cpp 3cf03257, MIT); every Q4_K tensor's whole byte range goes
through both and the f32 results are compared bit for bit (uint32 views). CPU only; skipped unless the real
slice and the scratch/ build are present.

  GLIMMER_REAL_SLICE  the real slice GGUF   (default: the plan's mangonel path)
  GLIMMER_LLAMA_SRC   the pinned llama.cpp  (default: scratch/llama-src, commit 3cf03257)
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import gguf, goldens  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
SLICE = pathlib.Path(os.environ.get(
    "GLIMMER_REAL_SLICE",
    "/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf"))
LLAMA_SRC = pathlib.Path(os.environ.get("GLIMMER_LLAMA_SRC", str(ROOT / "scratch" / "llama-src")))
BUILD = goldens.LLAMA_BUILD
LIBDIR = BUILD / "bin"
HELPER_SRC = pathlib.Path(__file__).with_name("q4k_dequant_ref.c")
WORK = ROOT / "scratch" / "q4k-ref"
HAVE = SLICE.exists() and (LIBDIR / "libggml-base.so").exists() and shutil.which("gcc") is not None


def build_helper() -> pathlib.Path:
    exe = WORK / "q4k_dequant_ref"
    if not exe.exists():
        # -ffp-contract=off: the C's d1*q - m1 must stay two roundings, as numpy's do (no FMA fusion)
        subprocess.run(["gcc", "-O2", "-std=c11", "-ffp-contract=off",
                        "-I", str(LLAMA_SRC / "ggml" / "src"), "-I", str(LLAMA_SRC / "ggml" / "include"),
                        str(HELPER_SRC), "-o", str(exe),
                        "-L", str(LIBDIR), "-lggml-base", f"-Wl,-rpath,{LIBDIR}"], check=True)
    return exe


@unittest.skipUnless(HAVE, "no real slice / no CPU llama.cpp build / no gcc")
class Q4KDequant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)
        cls.helper = build_helper()
        cls.r = gguf.Reader(SLICE)
        cls.names = sorted(n for n, t in cls.r.tensors.items() if t.type_name == "Q4_K")
        assert cls.names, "the slice has no Q4_K tensors"

    def test_bit_equal_on_every_real_q4_k_tensor(self):
        in_bin, out_f32 = WORK / "in.bin", WORK / "out.f32"
        worst = None
        for name in self.names:
            t = self.r.tensors[name]
            raw = self.r.raw(name)
            in_bin.write_bytes(raw)
            subprocess.run([str(self.helper), str(in_bin), str(out_f32)], check=True)
            got = np.fromfile(out_f32, dtype="<f4")
            want = gguf.decode("Q4_K", raw, t.shape).reshape(-1)
            out_f32.unlink()
            self.assertEqual(want.shape, got.shape, name)
            # bit-equal, not value-equal: the uint32 views catch a -0.0/0.0 or a 1-ulp difference
            self.assertTrue(np.array_equal(np.ascontiguousarray(want).view(np.uint32),
                                           np.ascontiguousarray(got).view(np.uint32)),
                            f"{name}: q4_k_decode is not bit-equal to llama.cpp's dequantize_row_q4_K")
            worst = name
        print(f"\n{len(self.names)} Q4_K tensors, all bit-equal (last: {worst})")
        in_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()