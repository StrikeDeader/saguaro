#!/usr/bin/env python3
"""tools/test_tuning_doc.py - every switch docs/TUNING.md names is real.

docs/TUNING.md is the short path through docs/SETTINGS.md (what to try on a given machine, in what order).
A guide that names a switch the code does not read is worse than no guide, so, in the style of
tools/test_settings_doc.py:

  * every SAGUARO_* / MAYA_* / STRATA_* name TUNING.md carries has a row in docs/SETTINGS.md;
  * every --flag TUNING.md carries is named in docs/SETTINGS.md (an engine option) or is a real
    saguaro.py command-line option (the installer's own: --calibrate, --bench, --report, ...);
  * every docs/SETTINGS.md or docs/SETUP.md anchor link in TUNING.md lands on a real heading there.

CPU only, no engine, no GPU: it reads the docs and runs saguaro.py's own --help. Run: python tools/test_tuning_doc.py
"""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "TUNING.md"
SETTINGS = ROOT / "docs" / "SETTINGS.md"
SETUP = ROOT / "docs" / "SETUP.md"

NAME = r"(?:SAGUARO|MAYA|STRATA)_[A-Z0-9_]+"
ENV_IN_GUIDE = re.compile(rf"\b({NAME})\b")
# a --flag as written in prose or a table: a double dash, lower-case words, not part of a longer word
FLAG_IN_GUIDE = re.compile(r"(?<![\w-])--([a-z][a-z0-9-]*[a-z0-9])(?![\w-])")
ANCHOR_LINK = re.compile(r"\]\((SETTINGS|SETUP)\.md#([a-z0-9-]+)\)")


def slug(heading):
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to dashes."""
    return re.sub(r"\s+", "-", re.sub(r"[^a-z0-9 -]", "", heading.strip().lower()))


class TuningDocTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(GUIDE.is_file(), f"{GUIDE} missing")
        self.guide = GUIDE.read_text(errors="replace")
        self.settings = SETTINGS.read_text(errors="replace")

    def test_env_names_are_documented(self):
        missing = sorted(n for n in set(ENV_IN_GUIDE.findall(self.guide))
                         if n.rstrip("_") not in self.settings)
        self.assertFalse(missing,
                         "settings named in docs/TUNING.md with no row in docs/SETTINGS.md: "
                         + ", ".join(missing))

    def test_flags_are_real(self):
        # (was a regex over saguaro.py's source text; P1 item 7: it runs the tool - the options the real
        # parser offers, read off its own --help.)
        run = subprocess.run([sys.executable, str(ROOT / "saguaro.py"), "--help"],
                             capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, SAGUARO_SH="1", COLUMNS="200"))
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        saguaro_flags = set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", run.stdout))
        missing = sorted(f for f in set(FLAG_IN_GUIDE.findall(self.guide))
                         if f"--{f}" not in self.settings and f"--{f}" not in saguaro_flags)
        self.assertFalse(missing,
                         "flags named in docs/TUNING.md that neither docs/SETTINGS.md names nor "
                         "saguaro.py offers: " + ", ".join(missing))
        self.assertTrue(saguaro_flags, "saguaro.py's --help offered no options: the check went blind")

    def test_anchor_links_land(self):
        headings = {}
        for doc in (SETTINGS, SETUP):
            headings[doc.name] = {slug(h) for h in re.findall(r"^#{1,6} (.+)$",
                                                              doc.read_text(errors="replace"), re.M)}
        missing = sorted(f"{doc}#{anchor}" for doc, anchor in ANCHOR_LINK.findall(self.guide)
                         if anchor not in headings[f"{doc}.md"])
        self.assertFalse(missing, "anchor links in docs/TUNING.md with no heading: " + ", ".join(missing))


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])
