"""tools/test_docs_new_engines.py - the user-facing text for Hy4-Flash and Inkling 2 Mini says what the code does: the
setup ids in the docs are ones the setup takes, the speeds are the measured ones the setup and the page quote
(hy4_fit.py, ik2_fit.py), the flags named are the layouts', the links resolve, and no page names upstream's programs.

    python -m unittest tools.test_docs_new_engines -v
"""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro  # noqa: E402
import maya_quants as Q  # noqa: E402
from families import hy4 as HY4F  # noqa: E402
from families import ik2 as IK2F  # noqa: E402

PAGES = {n: (ROOT / n).read_text(encoding="utf-8") for n in
         ("README.md", "CHANGELOG.md", "NOTICE.md", "docs/MODELS.md", "docs/SETUP.md", "docs/SPEEDS.md",
          "docs/HY4-FLASH.md", "docs/INKLING2-MINI.md")}


class Docs(unittest.TestCase):
    def test_setup_ids_are_the_setups(self):
        for name, text in PAGES.items():
            for ident in set(re.findall(r"--model ((?:hy4|inkling)[a-z0-9_.-]*)", text)):
                self.assertIsNotNone(Q.resolve(ident), f"{name}: --model {ident}")
        for ident in ("hy4-flash-maya-s", "hy4-flash-maya-xs", "hy4-flash-maya-m", "hy4-flash-maya-l", "inkling-2-mini"):
            self.assertIn(ident, PAGES["docs/MODELS.md"])       # (the ids are listed on the Models page)
            self.assertIsNotNone(Q.resolve(ident))
        self.assertIn("](docs/MODELS.md)", PAGES["README.md"])  # (the README's Tested on sends the reader there)

    def test_speeds_are_the_measured_ones(self):
        hy4 = PAGES["docs/HY4-FLASH.md"]
        dec, read = HY4F.MEASURED["maya-s"]
        self.assertIn(f"about {dec} tok/s", hy4)
        self.assertIn(f"about {read} tok/s", hy4)
        self.assertIn("4x Tesla T4", hy4)
        self.assertRegex(hy4, r"clocks\s+locked")
        ik2 = PAGES["docs/INKLING2-MINI.md"]
        for n in (1, 2):
            dec, read = IK2F.MEASURED[n]
            self.assertIn(f"about {dec} tok/s", ik2)
            self.assertIn(f"about {read} tok/s", ik2)
            self.assertIn(f"{n}x Tesla T4", ik2)
        # the README quotes no speeds since the redesign: they are on docs/SPEEDS.md, whose ~ cells are the
        # model pages' figures, and the CHANGELOG and the model pages still quote the same ones
        speeds = PAGES["docs/SPEEDS.md"]
        for n in (HY4F.MEASURED["maya-s"][0], IK2F.MEASURED[1][0], IK2F.MEASURED_AMD["offload"][0]):
            self.assertRegex(speeds, rf"(about |~){n}\b")
        for n in (HY4F.MEASURED["maya-s"][0], IK2F.MEASURED[1][0], IK2F.MEASURED[2][0]):
            self.assertRegex(PAGES["CHANGELOG.md"], rf"(about |~){n}\b")
        # Not a straight repoint: the old check also asserted these figures in docs/MODELS.md
        # and the Inkling two-card figure on its page. The MODELS.md check is dropped because
        # MODELS.md no longer carries speeds (its sections are now links to the model pages);
        # the Inkling two-card figure is not on its page, so SPEEDS.md carries it (checked above).
        hy4_page = (ROOT / "docs" / "models" / "hy4-flash.md").read_text(encoding="utf-8")
        self.assertRegex(hy4_page, rf"about {HY4F.MEASURED['maya-s'][0]}\b")
        ik2_page = (ROOT / "docs" / "models" / "inkling-2-mini.md").read_text(encoding="utf-8")
        self.assertRegex(ik2_page, rf"~{IK2F.MEASURED[1][0]}\b")   # (one T4; the two-card figure on the page is SPEEDS.md's)
        self.assertIn("](docs/SPEEDS.md)", PAGES["README.md"])

    def test_layout_flags_are_the_setups(self):
        self.assertIn("`" + " ".join(HY4F.T4_ARGS) + "`", PAGES["docs/HY4-FLASH.md"])
        self.assertIn("SAGUARO_HY4_HOT=1", PAGES["docs/HY4-FLASH.md"])
        t4 = lambda i: {"index": i, "name": "Tesla T4", "vram_gb": 16.0, "arch": "75"}   # noqa: E731
        for n in (1, 2):
            lay = IK2F.layout([t4(i) for i in range(n)])
            self.assertIn("`" + " ".join(lay["args"][:4]) + "`", PAGES["docs/INKLING2-MINI.md"])
        self.assertIn("nvidia-smi -lgc 1590,1590", PAGES["docs/HY4-FLASH.md"])

    def test_inkling_on_amd_is_said_alike_everywhere(self):
        """SETUP, MODELS, the setup's --help and AMD_SAGUARO.md say what the setup does (the 9070 XT
        box, 2026-11-22): Inkling 2 Mini runs on NVIDIA and on one AMD RDNA 3 / 4 GPU of 12 GB+ (the offload path),
        and is
        recommended there; the RX 9070 XT speeds quoted are ik2_fit's. The redesigned README states no requirement of
        its own - it calls NVIDIA and AMD equals and links the two pages - so it is checked that way.  (The saguaro.py
        source reads are gone - the source-text sweep: --help's description is saguaro.__doc__ itself; the
        --model-dir help's {IK2_SHOWN} template and model_pull.py's phrase have no cheap seam.)"""
        flat = lambda t: " ".join(t.split())   # noqa: E731
        readme, setup = flat(PAGES["README.md"]), flat(PAGES["docs/SETUP.md"])
        models = flat(PAGES["docs/MODELS.md"])
        amd = flat((ROOT / "docs" / "AMD_SAGUARO.md").read_text(encoding="utf-8"))
        self.assertNotIn("Hy4-Flash and Inkling 2 Mini on NVIDIA under Linux", readme)
        self.assertIn("NVIDIA and AMD are equals", readme)
        self.assertIn("](docs/SETUP.md#what-you-need)", readme)
        self.assertIn("](docs/MODELS.md)", readme)
        self.assertIn("one AMD RDNA 3 / 4 GPU of 12 GB or more", models)
        self.assertIn("16-23 GB AMD RDNA 3 / 4 GPU", models)
        self.assertIn("16-23 GB RDNA 3 / 4", amd)
        self.assertNotIn("NVIDIA Tesla T4 / RTX 20 and newer with 16 GB or more", setup)
        self.assertIn("one AMD RDNA 3 / 4 GPU of 12 GB or more", setup)
        self.assertIn("16-23 GB AMD RDNA 3 / 4 GPU", setup)
        self.assertNotIn("(20-40 minutes plus the download)", readme)
        self.assertIn("one AMD RDNA 3 / 4 GPU of 12 GB or more", flat(saguaro.__doc__))
        ik2 = flat(PAGES["docs/INKLING2-MINI.md"])
        for dec, read in IK2F.MEASURED_AMD.values():
            self.assertIn(f"about {dec} tok/s", ik2)
            self.assertIn(f"about {read}", ik2)

    def test_limits_and_licenses_are_said(self):
        for name in ("docs/HY4-FLASH.md", "docs/INKLING2-MINI.md"):
            text = PAGES[name]
            for part in ("One conversation at a time", "## Install", "## Speed", "## Limits"):
                self.assertIn(part, text, name)
        self.assertIn("Tencent Hy License", PAGES["docs/HY4-FLASH.md"])
        self.assertIn("LICENSE.hy4-flash", PAGES["docs/HY4-FLASH.md"])
        self.assertTrue((ROOT / "LICENSE.hy4-flash").is_file())
        self.assertIn("Apache 2.0", PAGES["docs/INKLING2-MINI.md"])
        self.assertIn("SAGUARO_HY4_VISION_F16=1", PAGES["docs/HY4-FLASH.md"])   # (pictures: measured on T4s, the FP16 path)
        self.assertIn("LICENSE.hy4-flash", PAGES["NOTICE.md"])
        self.assertNotIn("Project Maya", PAGES["NOTICE.md"])

    def test_links_resolve(self):
        for name, text in PAGES.items():
            base = (ROOT / name).parent
            for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
                if "://" in target or target.startswith("mailto:"):
                    continue
                if any(k in target for k in ("HY4", "INKLING", "hy4", "MODELS.md", "README.md")):
                    self.assertTrue((base / target).exists(), f"{name}: {target}")

    def test_no_upstream_program_names(self):
        """saguaro-hy4 / saguaro-ik2 everywhere a user reads; upstream's names only where the lineage is told.
        (The loop that read saguaro.py and the four serve/tools .py sources for these names is gone - the
        source-text sweep: no function-call replacement for a whole-file absence check.)"""
        for name, text in PAGES.items():
            self.assertNotIn("maya-hy4", text.replace("maya-hy4-flash-maya-s.json", ""), name)
            self.assertNotIn("maya-ik2", text, name)
        for name in ("docs/INKLING2.md", "tools/ik2/README.md", "tools/ik2/download.json"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("maya-vision", text, name)
            self.assertLessEqual(text.count("maya-ik2"), 1, name)           # (INKLING2.md: "upstream's maya-ik2")


if __name__ == "__main__":
    unittest.main()
