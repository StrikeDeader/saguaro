#!/usr/bin/env python3
"""tools/gate/g3.py - the G3 speed gate (ARCH 15.1's G3 row, SPEC's PERF-1/PERF-3/PERF-6, PLAN-migration P1 item
14): clock-locked, interleaved, the candidate no slower than the baseline beyond same-build noise.

G3 is the rule anything that can move speed is gated with (PERF-1: "no case is slower than the previous release
beyond the measured same-build noise (~3-5 %), checked clock-locked, interleaved, two loads per arm").  PERF-6:
the clock-lock refusal for multi-card NVIDIA hosts already runs before any measurement (run.py's GS checks).

Built from what exists (ARCH 15.1's G3 row), called and never copied: tools/maya_bench.py's --compare is the
interleaved A/B (the build that opens a round alternates - maya_bench's round_order - and --bench-rounds N gives
the loads per arm; the gate asks for 2), driven through tools/maya_golden.py's bench_command (the same command
builder the nightly uses: saguaro.py --config ... --bench --compare <baseline> --bench-rounds N).  The compare
line it prints ("compare B vs A | exact: ... | decode <cand> vs <base> <pct>% | 8K <cand> vs <base> <pct>% | ...")
is the gate's measurement; tools/needle_bench.py's read arms ride the same --bench's prompt reads (2K/8K today).

The PERF-3 row as arm list (ARCH 15.1's G3 row's ask) - COVERAGE below says what today's tools measure and what
they do not yet: the gate reports the uncovered arms in its result and verdict note rather than passing them
silently (a number the tool cannot produce is not a pass).

Inputs (--gate G3):
  --g3-baseline    the other build: maya_bench --compare's spec (a Saguaro folder or a git ref of this repo)
  --g3-rounds      the loads per arm (default 2 - PERF-1's "two loads per arm"; maya_bench alternates the order)
  --g3-tolerance   same-build noise (default 0.05 - PERF-1's ~3-5 %; the rule reads it as 5 %)
  --g3-lines       judge mode: a file of recorded compare lines (the run's stdout), no card, no engine

Pass rule (pure, `pass_rule` on the recorded compare lines / rows): every measured arm's candidate figure is at
least baseline * (1 - tolerance).  The worst arm and its percentage are named in the detail.

    tools/gate/run.py --gate G3 --host mangonel --config <cfg> --g3-baseline v1.3.10
    tools/gate/run.py --gate G3 --host mangonel --config <cfg> --g3-lines scratch/g3/compare.txt
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

GATE = "G3"
RULE = ("G3 speed: clock-locked, interleaved, two loads per arm, the candidate no slower than the baseline "
        "beyond same-build noise (~3-5 %) - PERF-1/PERF-3/PERF-6, ARCH 15.1")
ROOT = Path(__file__).resolve().parents[2]
TOLERANCE_DEFAULT = 0.05         # PERF-1's same-build noise, read as its upper end
ROUNDS_DEFAULT = 2               # PERF-1's "two loads per arm"

# The PERF-3 row as the arm list (SPEC's PERF-3: decode 1/2/4, 8K and 32K reads, TTFT under load, the
# long-context step) mapped to what today's tools measure (COVERAGE: measured | partial | not-yet).  An arm the
# tools cannot measure is reported, never passed silently.
COVERAGE = {
    "decode 1": "measured",          # maya_bench's standard decode median
    "decode 2": "measured",          # the gate's A/B 2-at-once arm (PLAN-g3-compare-parallel, issue #30); --bench-parallel's too
    "decode 4": "measured",          # the gate's A/B 4-at-once arm (PLAN-g3-compare-parallel, issue #30); --bench-parallel's too
    "8K read": "measured",           # the standard's 8K prompt reads
    "32K read": "not-yet",           # needle_bench.py measures it, but beside a server the gate does not own
    "TTFT under load": "not-yet",    # no tool measures it yet (ARCH 15.1's G3 row names it)
    "decode during a 65K read": "not-yet",
    "lone chat after a neighbour": "not-yet",
    "resume": "not-yet",
    "edits": "not-yet",
}

LINE_RE = re.compile(
    r"(?P<arm>decode|(?P<k>\d+)K|(?P<n>\d+) at once)\s+(?P<cand>[\d.]+)\s+vs\s+(?P<base>[\d.]+)\s+"
    r"(?P<pct>[+-][\d.]+)%"
    r"(?:\s*\(total\s+(?P<tcand>[\d.]+)\s+vs\s+(?P<tbase>[\d.]+)\s+(?P<tpct>[+-][\d.]+)%\))?")


def add_args(ap):
    g = ap.add_argument_group("G3 (speed)")
    g.add_argument("--g3-baseline", default=None, help="the baseline build: a Saguaro folder or a git ref")
    g.add_argument("--g3-rounds", type=int, default=ROUNDS_DEFAULT, help="loads per arm (default 2, PERF-1)")
    g.add_argument("--g3-tolerance", type=float, default=TOLERANCE_DEFAULT,
                   help="same-build noise the rule allows (default 0.05, PERF-1's ~3-5%%)")
    g.add_argument("--g3-lines", default=None, help="judge mode: a file of recorded compare lines")


def parse_lines(text: str) -> list:
    """The measured arms out of compare lines ("decode 55.3 vs 56.0 -1.2%", "8K 900 vs 910 -1.1%", and, from
    PLAN-g3-compare-parallel, the several-at-once arms "2 at once 20.8 vs 20.2 +3.0% (total 41.0 vs 40.4
    +1.5%)"): [{"arm", "cand", "base", "pct"}] in the order they appear.  A "N at once" arm's cand/base/pct is
    its per-answer tok/s - the figure the rule judges (issue #30's per-row decode) - and it carries the engine
    total alongside as "total_cand" / "total_base" / "total_pct" (reported, not separately judged).  Pure -
    recorded sample lines are the tests'."""
    rows = []
    for ln in (text or "").splitlines():
        for m in LINE_RE.finditer(ln):
            if m.group("k") is not None:
                arm = f"{m.group('k')}K read"
            elif m.group("n") is not None:
                arm = f"{m.group('n')} at once"
            else:
                arm = "decode"
            row = {"arm": arm, "cand": float(m.group("cand")), "base": float(m.group("base")),
                   "pct": float(m.group("pct"))}
            if m.group("tcand") is not None:
                row["total_cand"] = float(m.group("tcand"))
                row["total_base"] = float(m.group("tbase"))
                row["total_pct"] = float(m.group("tpct"))
            rows.append(row)
    return rows


def pass_rule(rows: list, tolerance: float = TOLERANCE_DEFAULT) -> tuple:
    """The pure PERF-1 rule on recorded rows: every arm's candidate at least base * (1 - tolerance).  -> (ok,
    detail) naming the worst arm."""
    if not rows:
        return False, "no measured arms in the recorded lines - nothing was measured, so nothing passed"
    bad = [r for r in rows if r["cand"] < r["base"] * (1.0 - tolerance)]
    if bad:
        worst = min(bad, key=lambda r: r["pct"])
        return False, (f"{len(bad)} of {len(rows)} arm(s) slower beyond the {(1-tolerance)*100:.0f}%-tolerance "
                       f"- worst: {worst['arm']} {worst['cand']:.1f} vs {worst['base']:.1f} ({worst['pct']:+.1f}%) "
                       f"(PERF-1: no case is slower beyond same-build noise)")
    return True, (f"{len(rows)} arm(s) within the {(1-tolerance)*100:.0f}% tolerance "
                  f"(worst {min(rows, key=lambda r: r['pct'])['pct']:+.1f}%)")


def uncovered_note() -> str:
    return ("PERF-3 arms today's tools do not measure (reported, not passed): "
            + ", ".join(a for a, c in COVERAGE.items() if c != "measured"))


def inputs(cfg: dict, host: str, *, engine: str, build_dir: Path, out: Path | None, a) -> dict:
    lines = getattr(a, "g3_lines", None)
    tol = float(getattr(a, "g3_tolerance", TOLERANCE_DEFAULT) or TOLERANCE_DEFAULT)
    rounds = int(getattr(a, "g3_rounds", ROUNDS_DEFAULT) or ROUNDS_DEFAULT)
    if lines:
        p = Path(lines)
        if not p.is_file():
            raise ValueError(f"--g3-lines {lines} is not a file - fix: save the compare run's stdout to it")
        return {"mode": "judge", "lines": p, "tolerance": tol, "rounds": rounds}
    base = getattr(a, "g3_baseline", None)
    if not base:
        raise ValueError("G3 needs --g3-baseline <the baseline build: a Saguaro folder or a git ref> - PERF-1 is "
                         "always against the previous release (fix: name the tag or folder)")
    return {"mode": "run", "baseline": base, "tolerance": tol, "rounds": rounds}


def plan(inp: dict, cfg_path=None, python=None, out=None) -> list:
    """The commands a run would issue: maya_golden's bench_command (the nightly's own builder - called, not
    copied), the compare against the baseline with the gate's rounds.  (The dry-run prints them.)"""
    if inp["mode"] != "run":
        return [f"[judge mode: apply PERF-1 to {inp['lines']}, run nothing]"]
    python = python or sys.executable
    sys.path.insert(0, str(ROOT / "tools"))
    import maya_golden as MG
    tokens = (Path(out) / "g3-tokens.json") if out else (ROOT / "scratch" / "g3-tokens.json")
    cmd = MG.bench_command(ROOT, Path(cfg_path), tokens, compare=inp["baseline"], rounds=inp["rounds"],
                           wait_min=10.0)
    return [cmd]


def run(inp: dict, *, runner, out: Path | None = None, cfg_path=None, python=None) -> tuple:
    """Judge recorded compare lines, or run the interleaved A/B and judge its line.  -> (ok, detail, measure)."""
    measure = {"coverage": COVERAGE, "note": uncovered_note()}
    if inp["mode"] == "judge":
        rows = parse_lines(Path(inp["lines"]).read_text(encoding="utf-8", errors="replace"))
        ok, detail = pass_rule(rows, inp["tolerance"])
        return ok, detail + " - " + measure["note"], dict(measure, rows=rows)
    inp = dict(inp, out=str(out) if out else "scratch")
    cmd = plan(inp, cfg_path, python, out)[0]
    p = runner(cmd)
    rows = parse_lines((p.stdout or "") + (p.stderr or ""))
    ok, detail = pass_rule(rows, inp["tolerance"]) if rows else (
        False, f"the compare run produced no compare lines (exit {p.returncode}) - its tail: "
        + ((p.stdout or "").strip().splitlines() or ["(no output)"])[-1])
    return ok, detail + " - " + measure["note"], dict(measure, cmd=cmd, exit=p.returncode, rows=rows,
                                                      stdout=(p.stdout or "")[-4000:])