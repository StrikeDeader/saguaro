"""tools/audit_sm61_half.py - no half / half2 ARITHMETIC may sit in a kernel the sm_61 (Pascal) CUDA pass of
engines/qfn can run.  On a Tesla P40 (GP102) FP16 arithmetic runs at 1/64 of FP32 - only half STORAGE and
conversion are cheap there - so an __hmul2 / __hfma2 in a kernel the P40 launches is a bug-class finding
(P40 prompt-read survey 2026-12-03: 631 tok/s, compute-bound, "no tensor cores, per-row math").

    python tools/audit_sm61_half.py [repo]   # exit 1 and the file:line of every site not in KNOWN

The scanned set is the one tools/check_pre75.py builds for the QFN targets (strata / saguaro_kq / saguaro_kq_tab
read as __CUDA_ARCH__ = 610 with SAGUARO_PRE75_BUILD), so the two tools agree on what the Pascal compile is.
A site is a compiled line that

  * calls a half-math intrinsic (__hmul / __hadd / __hfma / __hmax / ... with or without the 2 - the
    conversions __half2float / __float2half / ... are cheap storage work and NOT sites),
  * holds inline asm with an f16 / f16x2 math operation, or
  * names cublasHgemm / CUBLAS_COMPUTE_16F (an FP16-compute cuBLAS GEMM).

Each site needs an entry in KNOWN with its unreachability argument (the host gate or the __trap that keeps the
kernel off a 6.1 card) - the argument was checked by hand on 2026-12-03.  A new site exits 1; a stale entry
exits 1 too.  A kernel that runs on Pascal and multiplies with half arithmetic has no fix here: give it the
FP32 or dp4a path.  No GPU, no CUDA toolkit: it reads the sources.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_pre75 as c  # noqa: E402

# conversions: half <-> float is cheap on Pascal; only arithmetic on halves is the bug class
HALF_CONV_OK = {
    "__half2float", "__float2half", "__float2half_rn", "__float2half_rd", "__float2half_ru",
    "__float2half_rz", "__floats2half2_rn", "__half22float2", "__half2half2", "__low2float",
    "__high2float", "__float22half2_rn", "__low2half", "__high2half", "__low2half2", "__high2half2",
    "__halves2half2", "__lows2half2", "__highs2half2", "__halves2half2", "__ushort_as_half",
    "__half_as_ushort", "__floats2bfloat162_rn", "__bfloat162float", "__float2bfloat16", "__bfloat16_as_ushort",
}
HALF_MATH = re.compile(r"\b(__h(?:mul|add|sub|fma|div|neg|abs|max|min|sqrt|rsqrt|exp|exp2|log|log2|rcp|"
                       r"equals|eq|ne|lt|le|gt|ge)[0-9]?)\s*\(")
PTX_F16 = re.compile(r"\b(?:mul|fma|add|sub|max|min|set|abs|neg)\.[a-z0-9.]*f16")
CUBLAS_F16 = re.compile(r"\bcublasHgemm\b|\bCUBLAS_COMPUTE_16F\b|\bCUBLAS_COMPUTE_32F_FAST_16F\b")

# (file, what) -> why an sm_61 card never runs it.  Checked by hand 2026-12-03 (S4/P40 read-path audit).
KNOWN = {
    # gemm_iq_f16_w2_kernel (SAGUARO_PF_WMMA2 IQ4_NL w2 tiles, the __hmul2 sites): the kernel body sits in
    # #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 (the sm_60 pass compiles it empty) and
    # gemm_iq_f16_grouped (iq_kernels.cu:6278) returns false for major < 7 before any launch (:6284).
    ("engines/qfn/src/kernels/cuda/iq_kernels.cu", "__hmul2"):
        "w2 wmma tiles: body compiled empty pre-700, host gate major < 7 (iq_kernels.cu:6278,6284)",
    # i8x2_to_h2 (int8 -> exact half2 for the f16 mma): every kernel that calls it runs mma16816/mma884, which
    # __trap() in a build below sm_750, and qsa_prompt_attn_batch returns false for cc < 70 (2367), so a 6.1
    # card keeps the FP32 prompt-attention kernel (qsa_pattn.cu) and never launches these.
    ("engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu", "__hsub2"):
        "f16-mma prompt attention: mma16816/mma884 __trap below sm_750, dispatcher returns false for cc < 70 (2367) - the P40 runs the FP32 kernel",
}


def sites(root: Path) -> list:
    """[(file, line, kind, what)] of every half-arithmetic site the QFN sm_61 CUDA pass compiles."""
    out = []
    files = c.cuda_files(root)
    for rel in sorted(f for f, w in files.items() if c.WORLD_QFN in w):
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        stripped = c.strip_comments_and_strings(text)
        raw = text.split("\n")
        for no, line in c.compiled_lines(stripped, c.WORLD_QFN):
            for m in HALF_MATH.finditer(line):
                if m.group(1) not in HALF_CONV_OK:
                    out.append((rel, no, "intrinsic", m.group(1)))
                    break
            else:
                if c.ASM.search(line) and PTX_F16.search(c.raw_asm_text(raw, no)):
                    out.append((rel, no, "ptx", "f16 math in inline asm"))
                elif CUBLAS_F16.search(line):
                    out.append((rel, no, "cublas", "cublasHgemm / CUBLAS_COMPUTE_16F"))
    return out


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    got = sites(root)
    bad = [s for s in got if (s[0], s[3]) not in KNOWN]
    stale = [k for k in KNOWN if not any((s[0], s[3]) == k for s in got)]
    for rel, no, kind, what in bad:
        print(f"{rel}:{no}: half arithmetic ({what}) on a line the sm_61 (Pascal) QFN pass compiles - "
              f"give the kernel an FP32 or dp4a path on Pascal, or record its unreachability in KNOWN")
    for rel, what in sorted(stale):
        print(f"{rel}: {what} listed in KNOWN but no such site found any more - drop the entry")
    if not bad and not stale:
        n = len({f for f, w in c.cuda_files(root).items() if c.WORLD_QFN in w})
        print(f"audit_sm61_half: {n} CUDA source(s) of the QFN sm_61 pass - every half-arithmetic site "
              f"({len(got)}) sits in a kernel a 6.1 card does not launch ({len(KNOWN)} recorded)")
    return 1 if (bad or stale) else 0


if __name__ == "__main__":
    sys.exit(main())
