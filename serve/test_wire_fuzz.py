"""serve/test_wire_fuzz.py - the wire decoder fuzz harness's bounded runs (PLAN-p5-fuzz-replay
item 1: "A short bounded run (e.g. 60 s) is a unit test; the long run is a tool").  The harness is
tools/wire/fuzz_decode.py (CPU only, stdlib only, no atheris, no libFuzzer, no card); the C++ half
of the fuzzing is runtime/wire/tests/wire_fuzz.cpp, driven by tools/test_wire_cpp_fuzz.py.

What is pinned - the plan's bar for the generated decoders:
  * a short deterministic run (seed 42 x 2000 iterations): clean - every input either decodes (and
    re-encodes to the same answer, the handshake check entries included) or fails loudly with
    WireError; any other exception, or an unstable answer, fails the run;
  * the time-bounded run (the plan's "e.g. 60 s"): the harness fuzzes until the clock says so
    (--seconds), whatever the pace - the budget is overridable with SAGUARO_WIRE_FUZZ_SECONDS for a
    quick check; the long run stays the tool (fuzz_decode.py --iterations N / --seconds BIG).

    python -m unittest serve.test_wire_fuzz -v
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.wire.fuzz_decode as fuzz_decode  # noqa: E402


class BoundedFuzz(unittest.TestCase):
    def test_short_run_is_clean(self):
        # deterministic: the same seed gives the same inputs on every machine
        rc = fuzz_decode.main(["--seed", "42", "--iterations", "2000"])
        self.assertEqual(rc, 0)

    def test_bounded_run_is_clean(self):
        budget = os.environ.get("SAGUARO_WIRE_FUZZ_SECONDS", "60")
        rc = fuzz_decode.main(["--seed", "1", "--seconds", budget])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()