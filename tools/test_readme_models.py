"""tools/test_readme_models.py - README's "Tested on" table lists every model the setup offers (FAMILIES): a new
engine or model fails here until its row is added.

    python -m unittest tools.test_readme_models -v
"""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402


def table() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    part = text.split("## Tested on", 1)[1]
    return "\n".join(ln for ln in part.splitlines()[:40] if ln.startswith("|"))


class ReadmeModels(unittest.TestCase):
    def test_every_family_has_a_row(self):
        rows = table()
        for fam in maya.FAMILIES:
            name = re.sub(r" \(.*\)$", "", maya.FAMILY_SHOWN[fam])   # (QFN's "(saguaro-qfn)" engine note)
            name = re.sub(r"-\d{4}$", "", name)                      # (DeepSeek's "-1017" checkpoint date)
            self.assertIn(name, rows, f"README.md 'Tested on' has no row for {fam} ({name})")


if __name__ == "__main__":
    unittest.main()
