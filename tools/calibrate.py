"""Tune the engine's hardware-dependent settings on this PC (setup's --calibrate) - THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/strata.py carries it unchanged
(same sweeps, same outputs), and the driver writes what it keeps into the machine tuning profile
(var/tuning/<device-key>.toml, CFG-6) under the guardrails (D-024).  This entry point prints the new command;
the module's names re-export the driver's, so every caller (setup.py, the tests) and every patch a test sets
on them keeps working on the same code.  Removal is a later P item.

    python tools/calibrate_driver.py strata <strata-*.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from calibrate_driver.strata import (  # noqa: E402,F401  (the driver's family; re-exported as the old module was)
    DEFAULTS, MAX_NEW, MIN_GAIN, PCIE_FRACS, PIPE_TOKENS, PIPES, PROMPTS, SPEC_MIN_PS, Session, apply,
    arg_value, chat_ids, close, long_prompt, measure, pipe_number, pipe_sweep, pick, run, worker_candidates,
    with_arg,
)

COMMAND = "python tools/calibrate_driver.py strata <strata-*.json>"

if __name__ == "__main__":
    print("tools/calibrate.py is replaced by the one calibrate driver (P6 item 4): the same measurement, and the")
    print("machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")