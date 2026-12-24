#!/usr/bin/env python3
"""tools/nemochonk/nc_g3.py - NemoChonk's G3 speed row (PLAN-nemochonk section 7's G3 row: "the only speed
measure", Ken Q1), one candidate layout per run, driven by tools/nemochonk/nc_cards.py's g3 check.

What a row is (SPEC's PERF-3 via tools/gate/g3.py): 1/2/4 conversations decoding, 8K/32K prompt reads, TTFT
under load, decode during a 65K read, resume, edits.  Today's tools measure what they measure and the row
says so in its own words: this run drives the install's own bench (tools/maya_golden.py's bench_command - the
nightly's command builder, called not copied: saguaro.py --config ... --bench) and prints one canonical line
per arm:

    PERF3 <arm> <value> <unit>              a measured row (decode1 / decode2 / decode4 / read8k)
    PERF3-NOTMEASURED <arm> - <why>         an arm today's tools cannot measure (tools/gate/g3.py's
                                            COVERAGE: 32K reads ride needle_bench beside a server this gate
                                            does not own; TTFT under load, decode during a 65K read, resume
                                            and edits have no tool yet) - reported, never passed silently

The rows this run writes are the family's first: they BECOME the floors (D-011).  Against a baseline (another
layout's rows file, --baseline) the verdict is PERF-1's rule via tools/gate/g3.py's own pass_rule - every
common arm at least base * (1 - tolerance); that is also how the manager reads the candidate layouts against
each other to pick the host's default (Ken Q2: the fastest published file that fits and passes G2 - the pick
is his, the table is this run's).  The first row has no baseline and passes on having been measured.

    nc_g3.py --config CFG --port 8092 --out DIR [--baseline ROWS] [--tolerance 0.05] [--rounds N]
             [--wait-min 10] [--smoke]

Prints the PERF3 lines, the house PASS:/FAIL: line (cardrun's verdict) and exits with it.  The parsing and
the verdicts are pinned by tools/nemochonk/test_nc_cards.py - no card, no bench, no GPU here.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))

import maya_golden as MG                # noqa: E402  (the bench's command builder - the nightly's own)
import maya_bench as MB                 # noqa: E402  (the result line's parser)
import nc_cards as NC                   # noqa: E402  (the row grammar + the verdicts)
from cardrun import verdict             # noqa: E402  (the house PASS:/FAIL: line)

# the arms today's tools cannot measure, and why (tools/gate/g3.py's COVERAGE, read as this row's words)
NOTMEASURED = {
    "read32k": "maya_bench measures 2K/8K prompts; 32K rides tools/needle_bench.py beside a server this gate "
               "does not own (tools/gate/g3.py's COVERAGE)",
    "ttft-load": "no tool measures TTFT under load yet (ARCH 15.1's G3 row names it)",
    "decode-during-65k-read": "no tool measures decode during a 65K read yet (the load-based parity test, "
                              "nc_parity.py, is where it lands)",
    "resume": "no tool measures resume yet",
    "edits": "no tool measures edits yet",
}

AT_ONCE = re.compile(r"^\s*(\d+) at once: total ([0-9.]+) tok/s")
PROMPT_PART = re.compile(r"(\d+)K ([0-9.]+)")


def parse_bench_output(text: str) -> list:
    """The measured rows out of a --bench run's output: the result line's decode median ("decode 24.1 (...)"),
    the several-at-once section ("2 at once: total 41.2 tok/s") and its prompt reads ("8K 850").  -> rows in
    nc_cards' PERF3 grammar ([{"arm", "value", "unit"}]), in arm order.  Pure - canned outputs are the tests'."""
    rows = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        m = AT_ONCE.match(s)
        if m:
            n = int(m.group(1))
            if n in (1, 2, 4):
                rows.append({"arm": f"decode{n}", "value": float(m.group(2)), "unit": "tok/s"})
            continue
        try:
            rec = MB.parse_record(s)
        except ValueError:
            continue
        if rec["decode"]:
            rows.append({"arm": "decode1", "value": float(rec["decode"][0]), "unit": "tok/s"})
        for size, v in (rec["prompt"] or {}).items():
            if size == 8 * 1024:
                rows.append({"arm": "read8k", "value": float(v), "unit": "tok/s"})
    # one arm's last line wins (the bench prints the warm-up round before the measured one)
    out = {}
    for r in rows:
        out[r["arm"]] = r
    return [out[k] for k in sorted(out, key=lambda a: NC.PERF3_ARMS.index(a) if a in NC.PERF3_ARMS else 99)]


def parse_baseline(path: Path) -> list:
    """A recorded rows file (this tool's --out/rows.txt, or any PERF3-lines file) -> baseline rows."""
    rows, _ = NC.perf3_parse(path.read_text(encoding="utf-8", errors="replace"))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the layout's run config on this host")
    ap.add_argument("--port", type=int, default=8092, help="the bench's test server's port")
    ap.add_argument("--out", required=True, help="the run's folder (bench.log, tokens.json, rows.txt)")
    ap.add_argument("--baseline", default=None, metavar="ROWS",
                    help="a recorded rows file to compare against (PERF-1's rule via gate/g3.py); without "
                         "it the rows are the family's first and pass on having been measured")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="PERF-1's same-build noise (0: gate/g3.py's own 5%%)")
    ap.add_argument("--rounds", type=int, default=0, help="the bench's loads per arm (0: the bench's own)")
    ap.add_argument("--wait-min", type=float, default=10.0, help="the bench's quiet-machine wait (minutes)")
    ap.add_argument("--smoke", action="store_true", help="the bench's smoke run (two short answers)")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Path(a.config)
    tokens = out / "tokens.json"
    cmd = MG.bench_command(ROOT, cfg, tokens, rounds=a.rounds or 2, wait_min=a.wait_min, smoke=a.smoke)
    print(f"the command: {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    text = (p.stdout or "") + (p.stderr or "")
    (out / "bench.log").write_text(text, encoding="utf-8")
    if p.returncode or not tokens.exists():
        return verdict(False, f"the bench run failed (exit {p.returncode}) - see {out}/bench.log")

    rows = parse_bench_output(text)
    for r in rows:
        print(f"PERF3 {r['arm']} {r['value']} {r['unit']}", flush=True)
    for arm, why in sorted(NOTMEASURED.items()):
        print(f"PERF3-NOTMEASURED {arm} - {why}", flush=True)
    (out / "rows.txt").write_text(
        "".join(f"PERF3 {r['arm']} {r['value']} {r['unit']}\n" for r in rows)
        + "".join(f"PERF3-NOTMEASURED {arm} - {why}\n" for arm, why in sorted(NOTMEASURED.items())),
        encoding="utf-8")

    baseline = parse_baseline(Path(a.baseline)) if a.baseline else None
    tol = a.tolerance if a.tolerance > 0 else 0.05
    _rows, nom = NC.perf3_parse(text)
    ok, detail = NC.perf3_verdict(rows, nom, baseline, tol)
    if baseline is not None:
        detail = f"vs {a.baseline}: " + detail
    return verdict(ok, f"{cfg.name}: {detail}")


if __name__ == "__main__":
    sys.exit(main())