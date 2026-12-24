#!/usr/bin/env python3
"""tools/card_tests/p100_kl.py - the Tesla P100 KL check (docs/P100-TESTING.md): two saguaro-qfn --dump-logits files
of the same command, one with the sm_60 FP16 kernels off (SAGUARO_HGEMM_SM60=0 SAGUARO_SELECT_SM60=0, the reference)
and one with them on (the default on a P100), compared row by row: KL(ref || test), top-1 agreement, max |dlogit|.

    p100_kl.py --ref off.bin --test on.bin [--floor off2.bin] [--bar-ratio 1.5]

--floor: a second run of the reference arm; the run-to-run spread of the engine itself (expert placement rounds
differently between runs).  With it the verdict is PASS when the mean KL stays within --bar-ratio x the floor's
(or below 1e-3 nats), else CHECK.  Rows: the file's own header (int32 vocab, then int32 rows — the engine's
generate.cpp order, same as tools/qwen4/crosscheck.py), then FP32 rows.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def load(path: str) -> np.ndarray:
    vocab, rows = (int(x) for x in np.fromfile(path, dtype="<i4", count=2))
    return np.fromfile(path, dtype="<f4", offset=8).reshape(rows, vocab).astype(np.float64)


def compare(ref: np.ndarray, test: np.ndarray) -> dict:
    n = min(len(ref), len(test))
    if n == 0 or ref.shape[1] != test.shape[1]:
        raise SystemExit(f"p100_kl: the dumps do not match ({ref.shape} vs {test.shape})")
    r, t = ref[:n], test[:n]
    lp = r - r.max(1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    lq = t - t.max(1, keepdims=True)
    lq -= np.log(np.exp(lq).sum(1, keepdims=True))
    kl = (np.exp(lp) * (lp - lq)).sum(1)
    return {"rows": n, "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
            "top1": float((r.argmax(1) == t.argmax(1)).mean()), "max_dlogit": float(np.abs(r - t).max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--floor", default="")
    ap.add_argument("--bar-ratio", type=float, default=1.5)
    a = ap.parse_args(argv)
    ref = load(a.ref)
    on = compare(ref, load(a.test))
    print("on vs off: rows {rows}  KL mean {kl_mean:.6f} max {kl_max:.6f}  top-1 {top1:.4f}  max |dlogit| {max_dlogit:.4f}".format(**on))
    if not a.floor:
        print("verdict: CHECK (no --floor run: send these numbers)")
        return 0
    fl = compare(ref, load(a.floor))
    print("floor (off vs off): rows {rows}  KL mean {kl_mean:.6f} max {kl_max:.6f}  top-1 {top1:.4f}".format(**fl))
    ok = on["kl_mean"] <= max(a.bar_ratio * fl["kl_mean"], 1e-3)
    print(f"verdict: {'PASS' if ok else 'CHECK'} (bar: {a.bar_ratio} x the floor's mean KL, or 1e-3 nats)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
