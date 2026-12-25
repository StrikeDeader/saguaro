"""tools/test_all_quants_catalog.py - the all-quants catalog's own pins (PLAN-all-quants-catalog-141 step 3).

    python -m unittest tools.test_all_quants_catalog

Every entry of every tools/<family>/all_quants*.json must carry what the setup needs to offer the file and to
check one on arrival: the repo and the revision it is pinned to, every file's size and sha256, the publisher's
own bpw and score where the card prints one, and a summary of the weight types the file's own GGUF header
carries (read by HTTP range, no model downloaded).  A "runs" verdict must name a backend of its family and a
reason for anything it does not call "yes".  Nothing here is offered in the setup and no default changed
(ref/D-068.md): the catalogs are data, and this test is what keeps them honest until they are wired up.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATALOGS = sorted(ROOT.glob("tools/*/all_quants*.json"))
SHA = re.compile(r"^[0-9a-f]{64}$")          # an LFS file's sha256
BLOB = re.compile(r"^[0-9a-f]{40}$")         # a file that is not in LFS: the git blob's sha1, the API's only hash
REV = re.compile(r"^[0-9a-f]{40}$")
BACKENDS = ("cuda", "hip", "metal", "cpu")
VERDICTS = ("yes", "slow", "no", "unknown")
# the roles a GGUF header's tensors fall into (by tensor name)
ROLES = ("experts", "dense", "router", "attention", "embedding", "table", "head", "mtp", "vision", "drafter")


class AllQuantsCatalog(unittest.TestCase):
    def test_catalogs_exist(self):
        self.assertGreaterEqual(len(CATALOGS), 9, "the nine per-family catalogs are missing")

    def test_every_entry_is_pinned_and_summarised(self):
        for path in CATALOGS:
            cat = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("family", cat, path.name)
            self.assertIn("model", cat, path.name)
            self.assertIn("engine", cat, path.name)
            fam_engine = importlib.import_module("families." + cat["family"]).ENGINE
            self.assertEqual(cat["engine"].get("exe"), fam_engine["exe"], path.name)
            fam = cat["family"]
            for key, q in cat["quants"].items():
                where = f"{path.name}:{key}"
                self.assertRegex(q.get("repo", ""), r"^[\w.-]+/[\w.-]+$", where)
                self.assertRegex(q.get("revision", ""), REV, f"{where} is not pinned to a revision")
                self.assertRegex(q.get("date", ""), r"^\d{4}-\d{2}-\d{2}$", where)
                self.assertIn(q.get("license"), ("mit", "apache-2.0", "other"), where)
                self.assertIn(q.get("publisher"), ("unsloth", "ISTA-DASLab"),
                              f"{where}: the catalog is unsloth and ISTA-DASLab's files only (D-068)")
                self.assertGreater(q.get("gb", 0), 0, where)
                files = q.get("files") or {}
                self.assertTrue(files, f"{where} has no files")
                for name, (size, sha) in files.items():
                    self.assertRegex(name, r"\.gguf$", f"{where}: {name}")
                    self.assertIsInstance(size, int, f"{where}: {name} has no size")
                    self.assertGreater(size, 0, f"{where}: {name} has no size")
                    self.assertRegex(sha or "", SHA, f"{where}: {name} has no sha256")
                types = q.get("types")
                self.assertIsInstance(types, dict, f"{where} has no types summary")
                self.assertTrue(types, f"{where}'s types summary is empty")
                for role, ts in types.items():
                    self.assertIn(role, ROLES, f"{where}: unknown role {role}")
                    self.assertIsInstance(ts, list, f"{where}: {role} is not a list of types")
                    self.assertTrue(ts, f"{where}: {role} is empty")
                    for t in ts:
                        self.assertRegex(t, r"^[A-Z0-9_]+$", f"{where}: {role} names type {t!r}")
                runs = q.get("runs") or {}
                self.assertTrue(runs, f"{where} has no runs")
                self.assertEqual(set(runs) - {"why", "runs_why"}, set(cat["backends"]) | {"cpu"},
                                 f"{where}: runs must answer every backend of the family plus the CPU")
                for b, v in runs.items():
                    self.assertIn(v, VERDICTS, f"{where}: {b} is {v!r}, not a verdict")
                if any(v != "yes" for k, v in runs.items() if k != "why"):
                    self.assertTrue(q.get("runs_why"), f"{where} says not-yes with no reason")
                if q.get("gate") is not None:
                    self.assertTrue(q["gate"], f"{where} names no gate")
                    for line in q["gate"]:
                        self.assertRegex(line, r":\d+", f"{where}: a gate line names no file:line - {line}")

    def test_companions_are_pinned_too(self):
        for path in CATALOGS:
            cat = json.loads(path.read_text(encoding="utf-8"))
            for group, block in (cat.get("companions") or {}).items():
                for name, (size, sha) in (block.get("files") or {}).items():
                    self.assertIsInstance(size, int, f"{path.name}:{group}: {name}")
                    where = f"{path.name}:{group}: {name}"
                    if group == "aux":
                        # not in LFS: the API carries no sha256 for it, only the git blob's sha1 (the block says so)
                        self.assertRegex(sha or "", BLOB, f"{where} has no hash")
                    else:
                        self.assertRegex(sha or "", SHA, f"{where} has no sha256")

    def test_no_entry_claims_a_backend_the_family_does_not_have(self):
        for path in CATALOGS:
            cat = json.loads(path.read_text(encoding="utf-8"))
            for key, q in cat["quants"].items():
                for b in q.get("runs") or {}:
                    self.assertIn(b, tuple(cat["backends"]) + ("cpu",),
                                  f"{path.name}:{key}: {b} is not a backend of {cat['family']}")

    def test_the_two_publishers_only(self):
        seen = set()
        for path in CATALOGS:
            cat = json.loads(path.read_text(encoding="utf-8"))
            for q in cat["quants"].values():
                seen.add(q["repo"])
        self.assertTrue(seen, "no repo at all")
        for repo in seen:
            self.assertTrue(repo.startswith(("unsloth/", "ISTA-DASLab/")),
                            f"{repo}: the catalog is unsloth and ISTA-DASLab's files only (D-068)")


if __name__ == "__main__":
    unittest.main()