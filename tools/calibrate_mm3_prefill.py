"""The prefill calibration for MiniMax-M3.1 (maya-mm3): how this PC reads prompts fastest, measured on it -
THIN SHIM (P6 item 4).

The measurement lives in the one calibrate driver now: tools/calibrate_driver/mm3_prefill.py carries it
unchanged (the engine's own --calibrate-prefill run, the wide-chunk decode check, the same outputs), and the
driver writes what it keeps into the machine tuning profile (var/tuning/<device-key>.toml, CFG-6) under the
guardrails (D-024): the chunk - a tile size, an exact choice - is a row; the GEMM backend is rejected with
one line (a different GEMM library can round differently) and stays in the engine's own prefill-tune.txt,
which this family keeps writing.  This entry point prints the new command; the module's names re-export the
driver's - `run` through this module, so the stand-ins a test patches here (server, prompt_ids) reach the
driver exactly as the old module-global calls did.  Removal is a later P item.

    python tools/calibrate_driver.py mm3-prefill <saguaro-mm3.json>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate_driver.mm3_prefill as _D  # noqa: E402  (the driver's family)
from calibrate_driver.mm3_prefill import (  # noqa: E402,F401  (re-exported as the old module's names were)
    DECODE_LOSS, GEMMS, KEYS, TIMEOUT_S, TOKENS, WIDE_GAIN, command, prompt_ids, run_engine, server, without,
    wide_check, write_tune,
)

COMMAND = "python tools/calibrate_driver.py mm3-prefill <saguaro-mm3.json>"


def run(cfg: dict, say=print, runner=None):
    """The driver's mm3 prefill calibration, through this module: the names patched on it (server, prompt_ids)
    are the ones it runs with."""
    return _D.run(cfg, say=say, runner=runner, _via=sys.modules[__name__])


if __name__ == "__main__":
    print("tools/calibrate_mm3_prefill.py is replaced by the one calibrate driver (P6 item 4): the same")
    print("measurement, and the machine tuning profile (CFG-6) it writes.  Run:")
    print(f"    {COMMAND}")