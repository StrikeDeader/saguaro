"""Tune maya-ds4 for this PC (./saguaro.sh --calibrate on a DeepSeek-V4.1-Flash-1017 config) - THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/ds4_tp.py carries it unchanged
(same sweeps, same effective-TP grouping, same outputs), and the driver writes what it keeps into the machine
tuning profile (var/tuning/<device-key>.toml, CFG-6) under the guardrails (D-024: tp and cpu_threads are exact
choices - a placement, not a result change).  This entry point prints the new command; the module's names
re-export the driver's - `run` and `measure` through this module, so the patches a test or a caller sets here
(usable_cpus, tp_candidates, prompt_ids, and the GLM family's Session via CAL) reach the driver exactly as the
old module-global calls did.  Removal is a later P item.

    python tools/calibrate_driver.py ds4-tp <saguaro-ds4.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate_driver.ds4_tp as _D  # noqa: E402  (the driver's family)
from calibrate_driver.ds4_tp import (  # noqa: E402,F401  (re-exported as the old module's names were)
    CONFIRM_BELOW, GROUPS, KEYS, LONG_TOKENS, MIN_GAIN, PROMPT_FLOOR, REUSED_MAX, CAL, MQ, apply, arg,
    long_prompt_ids, med, profile_copy, prompt_ids, read_rate, start_measure, thread_candidates, tp_candidates,
    tp_group_widths, usable_cpus,
)

COMMAND = "python tools/calibrate_driver.py ds4-tp <saguaro-ds4.json>"


def run(cfg: dict, vram: list, say=print, start_engine=None):
    """The driver's ds4-tp calibration, through this module: the names patched on it (prompt_ids, and the
    candidate list tools/mm3/calibrate.py swaps in for tp_candidates) are the ones it runs with."""
    return _D.run(cfg, vram, say=say, start_engine=start_engine, _via=sys.modules[__name__])


def measure(cfg: dict, vram: list, short, long_ids, start_engine, say=print, fresh=None):
    """The driver's sweep, through this module: usable_cpus and tp_candidates resolve on it, as the old
    module-global calls did."""
    return _D.measure(cfg, vram, short, long_ids, start_engine, say=say, fresh=fresh,
                      _via=sys.modules[__name__])


if __name__ == "__main__":
    print("tools/calibrate_ds4_tp.py is replaced by the one calibrate driver (P6 item 4): the same measurement,")
    print("and the machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")