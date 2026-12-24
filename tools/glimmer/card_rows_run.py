#!/usr/bin/env python3
"""tools/glimmer/card_rows_run.py - the GL1.7 card harness rows' entry (card_rows.py's faces).

    ./tools/glimmer/card_rows_run.py --host mangonel            # the plan + the fake-backend dry run
    ./tools/glimmer/card_rows_run.py --host mortar --gate G3    # one gate
    ./tools/glimmer/card_rows_run.py --host paul --plan         # the plan only, nothing written

The rows the manager takes to the hosts (PLAN-gl1-7-harness.md: "Written, unit-tested on canned
outputs, not run (no card)"): the script renders the host's rows and dry-runs their mechanics on
the fake backend (card_rows.py's contract: no card, no real measurement, scripted stand-ins, every
result marked fake); the real figures are the manager's card-side work over the seams each row
names.  CPU only here - nothing this script does touches a card, starts a server or runs a GPU
program.

    --gate  G2 | G3 | G4 | GM | LOAD | ALL (the default)
    --plan  print the plan only, write nothing
    --out   the dry run's result table (default scratch/gl1-7/card-rows-<host>[-<gate>].json)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # tools/: not tools/glimmer, whose gguf.py would shadow gguf-py

from glimmer import card_rows as CR  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, choices=CR.HOSTS,
                    help="the card box the rows are for (the Mac is metal-unify's, Q12)")
    ap.add_argument("--gate", default="ALL", choices=("ALL",) + CR.GATES,
                    help="one gate's rows or all of them (the default)")
    ap.add_argument("--plan", action="store_true", help="the plan only, nothing written")
    ap.add_argument("--out", default=None, help="the dry run's result table "
                    "(default scratch/gl1-7/card-rows-<host>[-<gate>].json)")
    a = ap.parse_args(argv)
    gate = None if a.gate == "ALL" else a.gate
    print(CR.render_plan(a.host, gate), end="")
    if a.plan:
        return 0
    out = pathlib.Path(a.out) if a.out else (
        CR.ROOT / "scratch" / "gl1-7" /
        f"card-rows-{a.host}{'' if gate is None else '-' + gate.lower()}.json")
    results = CR.run_dry(a.host, gate, out)
    bad = [r for r in results if r["status"] == "fail"]
    rep = [r for r in results if r["status"] == "report"]
    print(f"dry run on the fake backend: {len(results)} rows, {len(bad)} fail, {len(rep)} report "
          f"(the fake figures exercise the grading; no card touched).  Table: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())