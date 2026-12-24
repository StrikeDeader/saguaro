"""tools/calibrate_driver.py - the entry point of the one calibrate driver (P6 item 4; ref/PLAN-migration.md P6.4).

    python tools/calibrate_driver.py <family> <config.json>   (families: strata glm ds4-tp draft ds4 mm3-prefill qfn)
    python tools/calibrate_driver.py families
    python tools/calibrate_driver.py check <profile.toml>

The driver itself is the package beside this file (tools/calibrate_driver/); this script is the path the old
entry points print.  An `import calibrate_driver` resolves to the package directory, which takes precedence
over a file of the same name, so importers (the shims, saguaro.py, setup.py, the tests) never reach this
script by accident.  The package's own bootstrap puts the repo root and tools/ on sys.path before anything
else is imported, so this file only has to do the same before the first import of the package.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calibrate_driver  # noqa: E402  (the package directory wins over this file for importers)

if __name__ == "__main__":
    sys.exit(calibrate_driver.main())