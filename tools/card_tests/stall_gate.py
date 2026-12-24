#!/usr/bin/env python3
"""tools/card_tests/stall_gate.py - PLAN-no-hard-stalls step 3: the release-gate stall check.

The gate (docs/RELEASE-CHECKS.md) runs an agent-like workload on the cards - 8-16 slots, 3-120 s pauses between
turns, one ~90K-token prompt read, one engine restart mid-run - and FAILS if any ALL-SLOT GAP exceeds 2 s: a stretch
where no batch window ran while agents were waiting (every slot decoding nothing), which is what a hard stall is.

A gap counts only while a slot has an answer in progress: the workload's pause between one answer's end and the next
request's admission is idle time, not a stall, and the detector says nothing about it (PLAN gate-read-stall (a),
CORRECTION 12-08 13:10 - the 1.3.5 run's three gate gaps, Paul's 55,871 ms and 113,306 ms and mortar's 10,051 ms,
were exactly this pause, counted against the first operation after the next admission; the detector now restarts its
gap at that admission).  This module counts the detector's lines, so it counts busy stretches only.

The engine's stall detector (engines/qfn/src/program/generate.cpp, SAGUARO_STALL_WARN_MS) names every such gap as it
happens, one line per stall::

    saguaro batch: stall <N> ms: <the step that held the loop>

This module is the gate's ANALYSIS half - pure (no card, no GPU, no server): it reads the engine log the card run
produced, pulls the detector's lines out of it, and decides PASS / FAIL against the gate's 2 s bar.  The card run
itself (tools/card_tests/stall_gate.sh) starts the server, drives the workload and feeds this its log; the run's
report carries the detector's lines whatever the verdict, so a PASS still says what the engine was doing between
windows and a FAIL names the step that held the loop.

run_verdict() weighs the card run's whole verdict: the stall verdict AND the workload's own health - a run that
did not run clean (failed turns, no completed turn, a failed restart) FAILs whatever the detector said, because a
degenerate run proves nothing (a PASS there would be about a load that never ran).

The detector's own bar (SAGUARO_STALL_WARN_MS, default 1500 ms) sits BELOW the gate's 2 s bar, so every gap the gate
would fail on is one the detector said; the driver may lower the detector's bar still to see the 1.5-2 s gaps a PASS
tolerates.  A gap the detector did not say is a gap this analysis cannot see - the detector is the measurement.

Run the analysis on a log (the card run's, or a fixture)::

    python tools/card_tests/stall_gate.py --log <engine log> [--gate-ms 2000]

Unit-tested (no card) by tools/card_tests/test_stall_gate.py.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# The gate's bar: an all-slot gap over this many ms is a hard stall and FAILS the run.
GATE_MS_DEFAULT = 2000

# The detector's line, exactly as generate.cpp's BatchStallWatch::check prints it:
#     saguaro batch: stall <N> ms: <the step that held the loop>
# N is printed "%.0f" (whole ms); the step is free text (a phase marker name).
STALL_RE = re.compile(r"saguaro batch: stall (\d+(?:\.\d+)?) ms: (.*)$")


class Stall:
    """One all-slot gap the detector said: its length in ms and the step that held the loop."""

    def __init__(self, ms: float, step: str, line_no: int):
        self.ms = ms
        self.step = step.strip()
        self.line_no = line_no

    def __repr__(self) -> str:
        return f"Stall({self.ms:.0f} ms, {self.step!r}, line {self.line_no})"


def parse_stall_lines(text: str) -> list[Stall]:
    """Every detector line in `text` (an engine log), in the order they appear.

    A line that does not parse is skipped (the log carries other lines); a stall's step is kept verbatim so the report
    can quote the phase marker the engine set.  The ms value is a float internally (the detector prints whole ms, but
    a fixture or a future "%.1f" should still parse).
    """
    out: list[Stall] = []
    for i, line in enumerate(text.splitlines(), 1):
        m = STALL_RE.search(line)
        if m is None:
            continue
        out.append(Stall(float(m.group(1)), m.group(2), i))
    return out


def worst(stalls: list[Stall]) -> Stall | None:
    """The longest stall, or None when there were none."""
    if not stalls:
        return None
    return max(stalls, key=lambda s: s.ms)


def verdict(stalls: list[Stall], gate_ms: float = GATE_MS_DEFAULT) -> tuple[bool, str]:
    """PASS / FAIL for the run.  FAIL when any all-slot gap the detector said exceeds `gate_ms`; the reason names the
    worst gap and the step that held it.  A run with no stalls PASSes (nothing stalled)."""
    if not stalls:
        return True, "no all-slot gap over the detector's bar: the batch never stalled"
    w = worst(stalls)
    over = [s for s in stalls if s.ms > gate_ms]
    if not over:
        return True, (f"the longest all-slot gap was {w.ms:.0f} ms ({w.step}), under the {gate_ms:.0f} ms gate")
    ow = max(over, key=lambda s: s.ms)
    return False, (f"{len(over)} all-slot gap(s) over the {gate_ms:.0f} ms gate; the worst was {ow.ms:.0f} ms: "
                   f"{ow.step} (log line {ow.line_no})")


def report(stalls: list[Stall], gate_ms: float = GATE_MS_DEFAULT) -> str:
    """The report the gate prints whatever the verdict: every detector line, the worst, and the verdict's reason."""
    ok, why = verdict(stalls, gate_ms)
    lines = [f"stall gate: {'PASS' if ok else 'FAIL'} - {why}",
             f"stall gate: detector lines: {len(stalls)}, gate: {gate_ms:.0f} ms"]
    if stalls:
        w = worst(stalls)
        lines.append(f"stall gate: worst gap {w.ms:.0f} ms: {w.step} (log line {w.line_no})")
        for s in sorted(stalls, key=lambda s: -s.ms)[:10]:
            lines.append(f"stall gate:   {s.ms:.0f} ms: {s.step} (log line {s.line_no})")
    else:
        lines.append("stall gate:   (the detector said nothing: no batch window was held over its bar while slots decoded)")
    return "\n".join(lines)


def run_verdict(errors: list[str], turns_done: int, stalls: list[Stall],
                gate_ms: float = GATE_MS_DEFAULT) -> tuple[bool, str]:
    """PASS / FAIL for the card run AS A WHOLE: the stall verdict plus the workload's own health.

    A run whose workload did not run clean proves nothing: a stall verdict on a degenerate run (every request
    failed, no turn completed) is void - the detector said nothing because no work ran, not because nothing
    stalled (REVIEW-RESULT finding 2).  FAIL when the stall verdict fails, when the restart itself failed, when
    any workload error is recorded (any error that is not the restart's own), or when no turn completed."""
    ok, why = verdict(stalls, gate_ms)
    if not ok:
        return False, why
    restart = [e for e in errors if e.startswith("restart")]
    workload = [e for e in errors if not e.startswith("restart")]
    if restart:
        return False, f"the mid-run restart failed: {restart[0]}"
    if workload:
        return False, (f"{len(workload)} workload error(s) - the run did not execute as intended, so its stall "
                       f"verdict is void: {workload[0]}")
    if turns_done <= 0:
        return False, ("no turn completed - the workload never ran, so the stall verdict does not cover a run "
                       "that did no work")
    return True, why


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="stall_gate.py", description=__doc__.splitlines()[0])
    ap.add_argument("--log", required=True, help="the engine log the card run produced (its stderr)")
    ap.add_argument("--gate-ms", type=float, default=GATE_MS_DEFAULT,
                    help=f"the all-slot gap that FAILS the run (default {GATE_MS_DEFAULT})")
    a = ap.parse_args(argv)
    text = Path(a.log).read_text(errors="replace")
    stalls = parse_stall_lines(text)
    print(report(stalls, a.gate_ms))
    ok, _ = verdict(stalls, a.gate_ms)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())