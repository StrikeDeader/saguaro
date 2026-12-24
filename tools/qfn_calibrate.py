"""QFN's drafter check: does the Lamina MTP layer make THIS PC faster? - THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/qfn.py carries it unchanged (the
draft family's harness, the same outputs), and the driver writes what it keeps into the machine tuning profile
(var/tuning/<device-key>.toml, CFG-6) under the guardrails (D-024) - for this family that is no row: a drafter
choice is a config decision, not a tuning-table field, and the driver says so in one line.  QFN's hardware
tuning is the strata family's (tools/calibrate_driver/strata.py).  This entry point prints the new command;
the module's names re-export the driver's, so every caller (saguaro.py, the tests) and every patch a test sets
on the harness (calibrate_draft's requests, measure) keeps working on the same code.  Removal is a later P
item.

    python tools/calibrate_driver.py qfn <saguaro-qwen3.8-flash-next-*.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from calibrate_driver.qfn import (  # noqa: E402,F401  (the driver's family; re-exported as the old module was)
    DOC_TOKENS, MIN_GAIN, MIN_TOKENS, decide, has_drafter, mtp_dir, option, profile_copy, run, start_qfn_engine,
    with_drafting, without,
)

COMMAND = "python tools/calibrate_driver.py qfn <saguaro-qwen3.8-flash-next-*.json>"

if __name__ == "__main__":
    print("tools/qfn_calibrate.py is replaced by the one calibrate driver (P6 item 4): the same measurement, and")
    print("the machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")