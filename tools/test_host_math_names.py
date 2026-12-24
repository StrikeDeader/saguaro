"""std::tanhf and its kin are in no C++ library before GCC 14's: a host source that writes one builds on a new
system and fails on Ubuntu 22.04 / 24.04 (found installing 1.4.0-rc2 on a PC with GCC 13, 2026-12-23).  Write ::tanhf."""
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD = re.compile(r"std::(?:tanh|erf|nearbyint|nextafter|round|log1p|fma|exp|exp2|expm1|log|log2|log10|pow|sqrt|fabs|floor|ceil|"
                 r"fmax|fmin|fmod|sin|cos|tan|sinh|cosh|atan|atan2|lround|trunc|rint|copysign|hypot|cbrt|ldexp)f\(")


class HostMathNames(unittest.TestCase):
    def test_no_std_float_suffix_names_in_host_sources(self):
        r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "include", "models", "src", "runtime", "app", "engines"],
                           capture_output=True, text=True)
        files = [f for f in r.stdout.split() if f.endswith((".hpp", ".cpp", ".inc", ".h", ".cu", ".cuh"))]
        if r.returncode or not files:
            self.skipTest("not a git checkout")
        bad = [f"{f}:{i}" for f in files
               for i, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1)
               if BAD.search(line)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
