#!/usr/bin/env python3
"""tools/glimmer/card_batch_mortar.py - the GL0.9 card batch's mortar face (gfx1201 + the 9800X3D).

    ./tools/glimmer/card_batch_mortar.py             # the plan + the fake-backend dry run
    ./tools/glimmer/card_batch_mortar.py --plan      # the plan only, nothing written

The batch the manager runs afterwards (PLAN-gl0-9-tuning.md: "one short script per host (mortar
~1 h ...), what each row measures and the pass bar; do NOT run it" - the job does not run it): the
five rows below, every one with what it measures and its pass bar, ~60 min of card time.  The
script renders the batch and dry-runs its mechanics on the fake backend (card_batch.py's contract:
no card, no real measurement, scripted stand-ins, every result marked fake); the real figures are
the manager's card-side work over the seams each row names.  CPU only here.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # tools/: not tools/glimmer, whose gguf.py would shadow gguf-py

from glimmer import card_batch as CB  # noqa: E402

HOST = "mortar"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true", help="the plan only, nothing written")
    ap.add_argument("--out", default=None,
                    help="the dry run's result table (default scratch/gl0-9/card-batch-mortar.json)")
    a = ap.parse_args(argv)
    print(CB.render_plan(HOST), end="")
    if a.plan:
        return 0
    out = pathlib.Path(a.out) if a.out else CB.ROOT / "scratch" / "gl0-9" / "card-batch-mortar.json"
    results = CB.run_dry(HOST, out)
    bad = [r for r in results if r["status"] == "fail"]
    print(f"dry run on the fake backend: {len(results)} rows, {len(bad)} fail "
          f"(the fake figures exercise the grading; no card touched).  Table: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())