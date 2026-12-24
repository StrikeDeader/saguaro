"""Tune the GLM engine's CPU lane for this PC (./saguaro.sh --calibrate) - THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/glm.py carries it unchanged
(same sweeps, same outputs), and the driver writes what it keeps into the machine tuning profile
(var/tuning/<device-key>.toml, CFG-6) under the guardrails (D-024).  This entry point prints the new command;
the module's names re-export the driver's - `run` through this module, so a name a caller or a test patches
here (prompt_ids) reaches the driver exactly as the old module-global call did.  Removal is a later P item.

    python tools/calibrate_driver.py glm <saguaro-<model>.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate_driver.glm as _D  # noqa: E402  (the driver's family)
from calibrate_driver.glm import (  # noqa: E402,F401  (re-exported as the old module's names were)
    CODE, CHUNKS_ENV, EXPLAIN, GROUP, KEYS, LISTS, MAX_ENV, MAX_NEW, MIN_GAIN, PCIE_SHARES, PROMPTS,
    READ_CHUNKS, SHARE_ENV, STOP_BELOW, THREADS_ENV, WRITES, Session, apply, cpu_list, close, engine_error,
    host_thread_extras, incumbent, lane_max, lane_max_env, measure, more_thread_candidates, pick,
    prompt_ids, reads_disk, smt_visible, thread_candidates, tune_keys, usage_copy, without_writes,
)

COMMAND = "python tools/calibrate_driver.py glm <saguaro-<model>.json>"


def run(cfg: dict, say=print, start_engine=None):
    """The driver's glm calibration, through this module: the names patched on it (prompt_ids, by a test or a
    caller) are the ones it runs with - as the old module-global call did."""
    return _D.run(cfg, say=say, start_engine=start_engine, _via=sys.modules[__name__])


if __name__ == "__main__":
    print("tools/calibrate_glm.py is replaced by the one calibrate driver (P6 item 4): the same measurement, and")
    print("the machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")