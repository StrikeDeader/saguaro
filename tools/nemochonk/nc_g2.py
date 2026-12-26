#!/usr/bin/env python3
"""tools/nemochonk/nc_g2.py - NemoChonk's G2 KL check (PLAN-nemochonk section 7's G2 row, Ken Q9): the card
half of the KL gate against the CPU reference, run by tools/nemochonk/nc_cards.py's g2 check on the card host
(it starts nothing itself - the KL mode judges files, the needle mode delegates to the gate's own tool).

The reference (the plan): llama.cpp at 3ea58b12 run on mangonel's CPU, BF16 + MXFP4 = the release bytes, F32
logits saved once per prompt length - tools/nemochonk/goldens.py `run` writes them (NCG1: the `tokens` record
and `llama.logits` (T, V) F32).  The bar: KL <= 1.5x the base-vs-base floor - tools/gate/g2.py's own pass
rule, called not copied.  The floor is THIS session's: the engine answered the same prompts a second time
from a second load (ds4_w4a8_kl's rule - "the only thing a KL means anything against").

Inputs, per prompt length <len> (2048 / 32768 / 120000 by default), under --golden DIR:
  golden-<len>.ncg   the CPU reference (NCG1: tokens, llama.logits)   - goldens.py run's output
  test-<len>.bin     OUR engine's logits over the SAME tokens, load 1  - the engine's --dump-logits file
                     (p100_kl.py's format: int32 vocab, int32 rows, FP32 rows; an NCG1 with a `logits`
                     record reads too)
  floor-<len>.bin    the same bodies answered a second time from a second load (the floor arm)
The engine-side dump command is N1.1's interface (the family's engine does not exist in this tree yet); the
run prints the template it expects so the manager fills the exe in:
  <engine> --model <the published GGUF> --dump-logits test-<len>.bin --tokens-file <golden-<len>.ncg's tokens>

Past 128K the reference is verified nowhere (llama.cpp's retrieval table stops at 128K, #35028), so the check
there is needle retrieval at 250K and 1M (Basalt's method; Ken Q9): --needles delegates each size to
tools/qwen4/long_ctx_check.py (its planted reference-number recall IS the needle; the pair item rides along at the
same size - the run says so).  A missing input refuses (exit 254, AWAY): a KL without its golden is a number
without a meaning, and a needle that was never run is a needle that failed.

    nc_g2.py --config CFG --port 8091 --out DIR --golden DIR [--prompts 2048,32768,120000]
             [--bar-ratio 1.5] [--needles 250000,1000000] [--timeout 7200]

Prints one "G2 <len> kl=.. floor=.. bar=.. PASS|FAIL" line per length, one "NEEDLE <size> PASS|MISS - .."
line per needle, the house PASS:/FAIL: line (cardrun's verdict), and exits with it.  The parsing and the
verdicts are pinned by tools/nemochonk/test_nc_cards.py - no card, no server, no GPU here.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))

import numpy as np                      # noqa: E402
import ncg                              # noqa: E402  (tools/nemochonk/ncg.py - beside this file)
import p100_kl as P100                  # noqa: E402  (the KL comparison - called, never copied)
from cardrun import verdict             # noqa: E402  (the house PASS:/FAIL: line)

sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import nc_cards as NC                   # noqa: E402  (the pure verdicts - the rules stated once)


def load_logits(path: Path) -> np.ndarray:
    """The logits of a dump: an NCG1's `logits` record, or p100_kl.py's bin (int32 vocab, int32 rows, FP32
    rows).  -> (rows, vocab) float64."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == b"NCG1":
        return np.asarray(ncg.read(path)["logits"], np.float64)
    return P100.load(str(path))


def kl_length(golden: Path, test: Path, floor: Path, bar_ratio: float) -> dict:
    """One prompt length: KL(golden || test) and KL(golden || floor) over matching rows, judged by
    tools/gate/g2.py's own pass_rule (via nc_cards.kl_verdict on one row).  -> the G2 row dict."""
    ref = load_logits(golden)
    t = load_logits(test)
    f = load_logits(floor)
    if ref.shape != t.shape or ref.shape != f.shape:
        raise ValueError(f"the dumps do not match the golden ({golden.name}: golden {ref.shape}, "
                         f"test {t.shape}, floor {f.shape}) - same tokens, same template, same order")
    on = P100.compare(ref, t)
    fl = P100.compare(ref, f)
    ok, _ = NC.kl_verdict([{"len": 0, "kl": on["kl_mean"], "floor": fl["kl_mean"], "bar": 0.0, "ok": True}],
                          bar_ratio)
    return {"len": golden.stem.split("-")[-1] if "-" in golden.stem else golden.stem,
            "kl": on["kl_mean"], "floor": fl["kl_mean"], "bar": max(bar_ratio * fl["kl_mean"], 1e-3),
            "ok": ok, "top1": on["top1"], "kl_max": on["kl_max"], "floor_top1": fl["top1"]}


def run_kl(golden_dir: Path, prompts: list, bar_ratio: float) -> tuple:
    """The KL mode over every asked length: -> (rows, missing).  A missing golden / test / floor file is
    collected, never guessed: the run refuses with every missing file named at once."""
    rows, missing = [], []
    for n in prompts:
        g = golden_dir / f"golden-{n}.ncg"
        t = golden_dir / f"test-{n}.bin"
        f = golden_dir / f"floor-{n}.bin"
        for p in (g, t, f):
            if not p.is_file():
                missing.append(str(p))
        if missing:
            continue
        rows.append(kl_length(g, t, f, bar_ratio))
    return rows, missing


def run_needles(config: str, port: int, out: Path, sizes: list, timeout: float) -> list:
    """The past-128K needle mode: each size delegated to tools/qwen4/long_ctx_check.py (grow-200k grows a
    conversation to the size with the planted reference number and checks it in the last turn; restore continues it
    from the saved folder; the pair item rides at the same size).  -> the NEEDLE rows."""
    rows = []
    for s in sizes:
        cmd = [sys.executable, str(ROOT / "tools" / "qwen4" / "long_ctx_check.py"),
               "--config", config, "--root", str(ROOT), "--port", str(port),
               "--long-tokens", str(s), "--pair-tokens", str(s), "--timeout", str(timeout),
               "--out", str(out / f"needle-{s}")]
        (out / f"needle-{s}").mkdir(parents=True, exist_ok=True)
        print(f"the command: {' '.join(cmd)}", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        text = (p.stdout or "") + (p.stderr or "")
        (out / f"needle-{s}" / "run.log").write_text(text, encoding="utf-8")
        tail = [ln for ln in text.strip().splitlines() if ln.strip()]
        why = tail[-1][:200] if tail else f"exit {p.returncode}"
        rows.append((s, p.returncode == 0, why if p.returncode else "reference number recalled"))
        print(f"NEEDLE {s} {'PASS' if p.returncode == 0 else 'MISS'} - {rows[-1][2]}", flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the family's run config on this host (the needle mode's "
                                                    "server; the KL mode only names it in the dump template)")
    ap.add_argument("--port", type=int, default=8091, help="the needle mode's test server's port")
    ap.add_argument("--out", required=True, help="the run's folder (the logs and the needle runs land here)")
    ap.add_argument("--golden", default=None, metavar="DIR",
                    help="the CPU reference's folder: golden-<len>.ncg + test-<len>.bin + floor-<len>.bin "
                         "per prompt length; without it the KL mode is skipped")
    ap.add_argument("--prompts", default=NC.PROMPT_LENGTHS, help="the KL prompt lengths (comma-separated)")
    ap.add_argument("--bar-ratio", type=float, default=1.5, help="the KL bar's ratio (default 1.5, SPEC's E1)")
    ap.add_argument("--needles", default=NC.NEEDLE_SIZES, help="the past-128K needle sizes (comma-separated; "
                                                               "empty skips the mode)")
    ap.add_argument("--timeout", type=float, default=7200.0, help="a needle run's per-step timeout")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = [int(x) for x in str(a.prompts).split(",") if x.strip()]
    sizes = [int(x) for x in str(a.needles).split(",") if x.strip()]

    kl_rows, needle_rows = [], []
    away = []
    if a.golden:
        kl_rows, missing = run_kl(Path(a.golden), prompts, a.bar_ratio)
        for r in kl_rows:
            print(f"G2 {r['len']} kl={r['kl']:.6f} floor={r['floor']:.6f} bar={r['bar']:.6f} "
                  f"{'PASS' if r['ok'] else 'FAIL'}   (top-1 {r['top1']:.4f}, KL max {r['kl_max']:.4f}, "
                  f"floor top-1 {r['floor_top1']:.4f})", flush=True)
        if missing:
            away.append("the golden folder lacks: " + ", ".join(missing)
                        + " - the CPU reference (tools/nemochonk/goldens.py run on mangonel's CPU) and the "
                          "engine's two dump arms (the template this run prints) must all be there")
        print("the engine's dump command (N1.1's interface - fill the exe in; the tokens are the golden's "
              "`tokens` record):", flush=True)
        for n in prompts:
            print(f"  <engine> --model <the published GGUF> --dump-logits {a.golden}/test-{n}.bin "
                  f"--tokens-file {a.golden}/golden-{n}.ncg   (and the same again for floor-{n}.bin, from a "
                  f"second load)", flush=True)
    if sizes:
        needle_rows = run_needles(a.config, a.port, out, sizes, a.timeout)

    if away:
        for why in away:
            print(f"AWAY: {why}", flush=True)
        print("AWAY: the inputs are not on this host", flush=True)
        return 254
    ok_kl, kl_detail = NC.kl_verdict(kl_rows, a.bar_ratio) if kl_rows else (False, "no KL rows")
    ok_nd, nd_detail = NC.needle_verdict(needle_rows) if sizes else (True, "no needle asked")
    parts = []
    if a.golden:
        parts.append(("KL: " + kl_detail) if ok_kl else ("KL BEYOND THE BAR: " + kl_detail))
    if sizes:
        parts.append("needles: " + nd_detail)          # nd_detail names the misses on a FAIL, so one line serves both
    ok = (ok_kl if a.golden else True) and (ok_nd if sizes else True)
    if not a.golden and not sizes:
        return verdict(False, "nothing to do: neither --golden nor --needles named")
    return verdict(ok, " | ".join(parts))


if __name__ == "__main__":
    sys.exit(main())