"""The speed calibration: does the DFlash2 drafter make THIS PC faster than the MTP block? - THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/draft.py carries it unchanged
(same warm-up, questions and sustained speed, same outputs), and the driver writes what it keeps into the
machine tuning profile (var/tuning/<device-key>.toml, CFG-6) under the guardrails (D-024) - for this family
that is no row: a drafter choice is a config decision, not a tuning-table field, and the driver says so in
one line.  This entry point prints the new command; the module's names re-export the driver's - `run` through
this module, so the patches a test sets here (requests, measure) reach the driver exactly as the old
module-global calls did.  Removal is a later P item.

    python tools/calibrate_driver.py draft <saguaro-<model>.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate_driver.draft as _D  # noqa: E402  (the driver's family)
from calibrate_driver.draft import (  # noqa: E402,F401  (re-exported as the old module's names were)
    ANSWER, DOC_TOKENS, MIN_GAIN, MIN_TOKENS, QUESTIONS, WARM_ANSWER, answer, measure, requests, with_dflash,
    without_dflash,
)

COMMAND = "python tools/calibrate_driver.py draft <saguaro-<model>.json>"


def run(other: dict, dflash: dict, say=print, start_engine=None, other_label: str = "the MTP block"):
    """The driver's draft calibration, through this module: the names patched on it (requests, measure, by a
    test or a caller) are the ones it runs with - as the old module-global calls did."""
    return _D.run(other, dflash, say=say, start_engine=start_engine, other_label=other_label,
                  _via=sys.modules[__name__])


if __name__ == "__main__":
    print("tools/calibrate_draft.py is replaced by the one calibrate driver (P6 item 4): the same measurement, and")
    print("the machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")