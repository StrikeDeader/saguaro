"""tools/test_quant_tree.py - the tree's own tests (PLAN-all-quants-setup-141 item 5).

    python -m unittest tools.test_quant_tree

Two halves.  The first builds a whole tree from a FAKE catalog in a temporary folder (the module's catalog_dir):
the front list with the recommendation marked, the branch order (unsloth, ISTA-DASLab, then the family's own
makers), the per-backend states (a "no" verdict listed as "not supported yet", never hidden, never selectable;
the slow path said; an unread gate "unknown"), --quant's resolution (an exact own key wins over a fuzzy catalog
match, an alias answers as the flow key), the fetch plan (companions by the table's roles, the shared table when
the entry's own note points at it, None for the flow's own files) and the menu text.  The second half holds the
nine real catalogs to the same rules: every tree builds, every leaf resolves back to itself, every catalog file's
fetch plan is pinned and hashed.  Nothing here touches a GPU or the network: the catalogs are data.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import quant_tree as QT  # noqa: E402

SHA = re.compile(r"^[0-9a-f]{64}$")
REAL_IDS = tuple(QT.CATALOGS)

# ------------------------------------------------------------------------------------------------ the fake family
FAKE_TABLE = {
    "name": "Fake-7B",
    "picks": [
        ("fake-s", "the setup's measured default"),
        ("ISTA-DASLab:IQ2_XXS", "the publisher's own score: 99.7% of base"),
        ("unsloth:UD-Q4_K_XL", "unsloth's build, a step below in size"),
    ],
    "rec": {"16gb": "fake-xs", "any": "fake-s"},
    "own": [
        ("Maya", [
            ("fake-s", "Fake-S", 10.0, "Saguaro's own quant"),
            ("fake-xs", "Fake-XS", 5.0, "the smallest of Saguaro's"),
            ("ud-q4_k_xl", "UD-Q4_K_XL (ours)", 8.0, "the setup's own pin of that name"),
        ]),
    ],
    "alias": {"unsloth/Fake-Same-GGUF:Q4_K_M": "fake-s2"},
    "companions": ["mmproj"],
}

FAKE_CATALOG = {
    "family": "fake",
    "model": "Fake-7B",
    "quants": {
        "unsloth/Fake-GGUF:UD-Q4_K_XL": {
            "repo": "unsloth/Fake-GGUF", "revision": "a" * 40, "publisher": "unsloth", "gb": 8.0,
            "score": "98.0% same top token",
            "files": {"UD-Q4_K_XL/fake-00001-of-00002.gguf": [4000000000, "1" * 64],
                      "UD-Q4_K_XL/fake-00002-of-00002.gguf": [4000000000, "2" * 64]},
            "types": {"experts": ["Q4_K"], "table": ["IQ4_NL"]},
            "runs": {"cuda": "yes", "hip": "yes", "metal": "unknown", "cpu": "unknown"},
        },
        "unsloth/Fake-Slow-GGUF:Q8_0": {
            "repo": "unsloth/Fake-Slow-GGUF", "revision": "c" * 40, "publisher": "unsloth", "gb": 9.0,
            "files": {"fake-q8_0.gguf": [9000000000, "8" * 64]},
            "types": {"experts": ["Q8_0"]},
            "note": "the fast path refuses it; the reference path (SAGUARO_GLM_SLOW=1) may take it",
            "runs": {"cuda": "no", "hip": "no", "metal": "unknown", "cpu": "unknown"},
        },
        "unsloth/Fake-Same-GGUF:Q4_K_M": {
            "repo": "unsloth/Fake-Same-GGUF", "revision": "d" * 40, "publisher": "unsloth", "gb": 6.0,
            "files": {"fake-q4_k_m.gguf": [6000000000, "9" * 64]},
            "types": {"experts": ["Q4_K"]},
            "runs": {"cuda": "yes", "hip": "yes", "metal": "unknown", "cpu": "unknown"},
        },
        "ISTA-DASLab/Fake-GGUF:IQ2_XXS": {
            "repo": "ISTA-DASLab/Fake-GGUF", "revision": "b" * 40, "publisher": "ISTA-DASLab", "gb": 3.0,
            "score": "99.7% of base (93.52)",
            "files": {"IQ2_XXS/fake-iq2_xxs.gguf": [3000000000, "3" * 64]},
            "types": {"experts": ["IQ2_XXS"], "table": ["IQ4_NL"]},
            "note": 'the shards run past the repo: companions include the shared "table" at the root',
            "runs": {"cuda": "yes", "hip": "no", "metal": "unknown", "cpu": "unknown"},
            "runs_why": ["hip: BF16 experts, the gate refuses them"],
        },
        "ISTA-DASLab/Fake-GGUF:IQ1_M": {
            "repo": "ISTA-DASLab/Fake-GGUF", "revision": "b" * 40, "publisher": "ISTA-DASLab", "gb": 2.0,
            "files": {"IQ1_M/fake-iq1_m.gguf": [2000000000, "4" * 64]},
            "types": {"experts": ["IQ1_M"]},
            "runs": {"cuda": "yes", "hip": "yes", "metal": "unknown", "cpu": "unknown"},
        },
    },
    "companions": {
        "mmproj": {"files": {"mmproj-F16.gguf": [800000000, "5" * 64],
                             "mmproj-BF16.gguf": [900000000, "6" * 64]}},
        "table": {"files": {"Fake-Engram-IQ4_NL.gguf": [700000000, "7" * 64],
                            "sub/Other-Q6_K.gguf": [100000000, "0" * 64]}},
    },
}


class FakeCatalogTree(unittest.TestCase):
    """The whole tree from a fake catalog: the module's catalog_dir, a patched table, no GPU, no network."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="qt-fake-")
        cls.dir = pathlib.Path(cls._tmp.name)
        (cls.dir / "all_quants_fake.json").write_text(json.dumps(FAKE_CATALOG), encoding="utf-8")
        cls._saved_table = QT.TABLES.get("fake")
        QT.TABLES["fake"] = FAKE_TABLE
        QT.clear_cache()

    @classmethod
    def tearDownClass(cls):
        if cls._saved_table is None:
            QT.TABLES.pop("fake", None)
        else:
            QT.TABLES["fake"] = cls._saved_table
        QT.clear_cache()
        cls._tmp.cleanup()

    def build(self, pc=None, backend="cuda", rec=None):
        return QT.build("fake", pc, backend, self.dir, rec)

    def test_front_list_recommendation_first_and_marked(self):
        # (a 16 GB PC: the table's "16gb" rec is fake-xs - not among the picks, so the tree inserts it first)
        tree = self.build({"vram_gb": 16.0, "ram_gb": 32.0})
        self.assertIsNotNone(tree)
        self.assertEqual(tree.name, "Fake-7B")
        self.assertEqual(tree.rec_leaf, "fake-xs")
        self.assertEqual(tree.front[0].leaf, "fake-xs")
        self.assertTrue(tree.front[0].rec)
        self.assertIn("measured default", tree.front[0].note)
        self.assertEqual([f.leaf for f in tree.front[1:3]], ["fake-s", "ISTA-DASLab/Fake-GGUF:IQ2_XXS"])
        options, keys, default = QT.front_rows(tree, {"vram_gb": 16.0, "ram_gb": 32.0})
        self.assertEqual(keys[default], "fake-xs")
        self.assertTrue(options[0][0].endswith("*"))
        self.assertEqual(options[0][1], "recommended for this PC")

    def test_branch_order_makers_then_own(self):
        # (PLAN item 1: unsloth, ISTA-DASLab first; the family's own makers after, in the table's order)
        tree = self.build({"vram_gb": 16.0, "ram_gb": 32.0})
        self.assertEqual([b.maker for b in tree.branches], ["unsloth", "ISTA-DASLab", "Maya"])
        unsloth = tree.branch("unsloth")
        self.assertEqual([f.leaf for f in unsloth.files],       # (smallest to largest)
                         ["fake-s2", "unsloth/Fake-GGUF:UD-Q4_K_XL", "unsloth/Fake-Slow-GGUF:Q8_0"])
        self.assertEqual(unsloth.files[0].kind, "alias")        # (the catalog file the flow already has by key)
        self.assertEqual(unsloth.files[0].leaf, "fake-s2")
        self.assertEqual(tree.branch("Maya").count, 3)

    def test_states_per_backend(self):
        # (PLAN item 2: a "no" is listed as "not supported yet", never hidden, never selectable; the slow path
        #  says so; an unread gate is "unknown" - and all of them stay in the branch's rows)
        hip = self.build({"vram_gb": 24.0, "ram_gb": 32.0}, "hip")
        ista = {f.leaf: f for f in hip.branch("ISTA-DASLab").files}
        self.assertEqual(ista["ISTA-DASLab/Fake-GGUF:IQ2_XXS"].state, "not supported yet")
        self.assertFalse(ista["ISTA-DASLab/Fake-GGUF:IQ2_XXS"].selectable)
        self.assertIn("BF16 experts", ista["ISTA-DASLab/Fake-GGUF:IQ2_XXS"].why)
        self.assertTrue(ista["ISTA-DASLab/Fake-GGUF:IQ1_M"].selectable)
        labels = [row[0] for row in QT.branch_rows(hip, "ISTA-DASLab", {"vram_gb": 24.0})[0]]
        self.assertTrue(any("[not supported yet]" in x for x in labels))   # (listed, not hidden)
        cuda = self.build({"vram_gb": 16.0, "ram_gb": 32.0}, "cuda")
        slow = next(f for f in cuda.branch("unsloth").files if f.leaf == "unsloth/Fake-Slow-GGUF:Q8_0")
        self.assertEqual(slow.state, "slow path only")
        self.assertTrue(slow.selectable)
        metal = self.build(None, "metal")
        self.assertEqual(next(f for f in metal.branch("unsloth").files
                              if f.leaf == "unsloth/Fake-GGUF:UD-Q4_K_XL").state, "unknown")

    def test_resolve_exact_own_wins_alias_answers_catalog_fuzzy(self):
        # (the fix this job made: an exact own key or flow key wins over a fuzzy catalog match - the setup's own
        #  file, not the repo's newer publish of a near-named one)
        self.assertEqual(QT.resolve("fake", "ud-q4_k_xl", self.dir), "ud-q4_k_xl")     # (own, not unsloth's)
        self.assertEqual(QT.resolve("fake", "fake-s", self.dir), "fake-s")
        self.assertEqual(QT.resolve("fake", "fake-s2", self.dir), "fake-s2")           # (an alias flow key)
        self.assertEqual(QT.resolve("fake", "unsloth/Fake-Same-GGUF:Q4_K_M", self.dir), "fake-s2")
        self.assertEqual(QT.resolve("fake", "ISTA-DASLab:IQ2_XXS", self.dir),
                         "ISTA-DASLab/Fake-GGUF:IQ2_XXS")
        self.assertEqual(QT.resolve("fake", "iq2_xxs", self.dir), "ISTA-DASLab/Fake-GGUF:IQ2_XXS")
        self.assertIsNone(QT.resolve("fake", "no-such-file", self.dir))

    def test_fetch_plan_companions_and_own(self):
        # (PLAN item 4: the matching mmproj / MTP / table come with the pick; the flow's own files have no plan)
        self.assertIsNone(QT.fetch_plan("fake", "fake-s", self.dir))                   # (own)
        self.assertIsNone(QT.fetch_plan("fake", "fake-s2", self.dir))                  # (alias: the flow has it)
        plan = QT.fetch_plan("fake", "unsloth:UD-Q4_K_XL", self.dir)
        self.assertEqual(plan["repo"], "unsloth/Fake-GGUF")
        self.assertEqual(len(plan["files"]), 2)
        self.assertEqual([c["role"] for c in plan["companions"]], ["mmproj"])
        self.assertEqual(plan["companions"][0]["path"], "mmproj-F16.gguf")             # (F16 preferred)
        self.assertAlmostEqual(plan["total_gb"], (8e9 + 0.8e9) / 1e9, places=6)
        plan = QT.fetch_plan("fake", "ISTA-DASLab:IQ2_XXS", self.dir)
        roles = [c["role"] for c in plan["companions"]]
        self.assertEqual(roles, ["mmproj", "table"])                                   # (the note points at it)
        table = next(c for c in plan["companions"] if c["role"] == "table")
        self.assertEqual(table["path"], "Fake-Engram-IQ4_NL.gguf")                     # (the entry's own type)

    def test_recommend_fit_word_and_hardware_classes(self):
        self.assertEqual(QT.recommend("fake", {"vram_gb": 16.0}), "fake-xs")           # (the "16gb" rec)
        self.assertEqual(QT.recommend("fake", {"vram_gb": 24.0}), "fake-s")            # (the "any" rec)
        self.assertEqual(QT.recommend("fake", {"gpus": [{"vram_gb": 24}, {"vram_gb": 24}]}), "fake-s")
        self.assertEqual(QT.recommend("fake", {"gpus": [{"vram_gb": 15}] * 4}), "fake-s")
        self.assertEqual(QT.fit_word(10.0, {"vram_gb": 16.0, "ram_gb": 0.0}), "all on the cards")
        self.assertEqual(QT.fit_word(10.0, {"vram_gb": 4.0, "ram_gb": 32.0}), "part in RAM")
        self.assertEqual(QT.fit_word(10.0, {"vram_gb": 1.0, "ram_gb": 2.0}), "does not fit")
        self.assertEqual(QT.fit_word(10.0, None), "")

    def test_menu_text_and_branch_rows_shape(self):
        text = QT.menu_text("fake", {"vram_gb": 16.0, "ram_gb": 32.0}, "cuda", self.dir)
        self.assertIn("== Fake-7B (fake) - the tree ==", text)
        self.assertIn("front list", text)
        self.assertIn("branch unsloth (3 files", text)
        self.assertIn("branch Maya (3 files", text)
        self.assertIn("*", text)
        options, keys, _ = QT.branch_rows(self.build(), "unsloth", {"vram_gb": 16.0, "ram_gb": 32.0})
        self.assertEqual(options[-1][0], "back")
        self.assertIsNone(keys[-1])
        for row in options[:-1]:
            self.assertEqual(len(row), 3)


class RealCatalogs(unittest.TestCase):
    """The nine real catalogs held to the same rules: every tree builds, every leaf resolves back to itself,
    every catalog file's fetch plan is pinned and hashed.  Data only - no GPU, no network."""

    PC = {"vram_gb": 24.0, "ram_gb": 64.0}

    def test_every_tree_builds_with_a_recommendation(self):
        for mid in REAL_IDS:
            with self.subTest(mid):
                # (GLM's rec is "flow": the flow's own pick marks the front - "Maya-S24" here, as the flow's.
                #  The others: the table's per-hardware rec (rec=None).  An explicit rec now marks any table -
                #  REVIEW-RESULT F2's one-source principle, extended: tree_rec reads every flow's own rule and
                #  the tree's mark and the model question's answer are one computation.)
                tree = QT.build(mid, self.PC, "cuda", rec="Maya-S24" if mid == "glm" else None)
                self.assertIsNotNone(tree, f"{mid} has no tree")
                self.assertTrue(tree.front, f"{mid}'s front list is empty")
                self.assertIsNotNone(tree.rec_leaf, f"{mid} has no recommendation for a 24 GB PC")
                self.assertIn(tree.rec_leaf, {f.leaf for f in tree.front})
                self.assertTrue(tree.front[0].rec)
                self.assertTrue(tree.branches, f"{mid} has no branches")

    def test_branches_start_unsloth_then_ista(self):
        for mid in REAL_IDS:
            with self.subTest(mid):
                makers = [b.maker for b in QT.build(mid, self.PC, "cuda").branches]
                # (the plan's maker order where the catalog has those makers: glm and mm3 carry no ISTA-DASLab
                #  entries - their branches are unsloth's and their own makers')
                self.assertEqual([m for m in makers if m in ("unsloth", "ISTA-DASLab")],
                                 [m for m in ("unsloth", "ISTA-DASLab") if m in makers],
                                 f"{mid}: the plan's maker order (PLAN item 1)")

    def test_every_leaf_resolves_back_to_itself(self):
        for mid in REAL_IDS:
            with self.subTest(mid):
                tree = QT.build(mid, self.PC, "cuda", rec="Maya-S24")
                leaves = [f.leaf for f in tree.front] + [f.leaf for b in tree.branches for f in b.files]
                for leaf in leaves:
                    self.assertEqual(QT.resolve(mid, leaf), leaf, f"{mid}: {leaf} does not resolve to itself")

    def test_every_catalog_file_has_a_pinned_fetch_plan(self):
        for mid in REAL_IDS:
            with self.subTest(mid):
                tree = QT.build(mid, self.PC, "cuda", rec="Maya-S24")
                for b in tree.branches:
                    for f in b.files:
                        if f.kind != "catalog":
                            self.assertIsNone(QT.fetch_plan(mid, f.leaf),
                                              f"{mid}: {f.leaf} is a {f.kind} - the flow's own, no plan")
                            continue
                        plan = QT.fetch_plan(mid, f.leaf)
                        self.assertIsNotNone(plan, f"{mid}: {f.leaf} has no fetch plan")
                        self.assertRegex(plan["repo"], r"^[\w.-]+/[\w.-]+")
                        self.assertRegex(plan["revision"], r"^[0-9a-f]{40}$")
                        self.assertTrue(plan["files"], f"{mid}: {f.leaf} plans no files")
                        for e in plan["files"] + plan["companions"]:
                            self.assertRegex(e["sha256"] or "", SHA, f"{mid}: {e['path']} is not hashed")
                            self.assertGreater(e["size"], 0)
                        self.assertAlmostEqual(plan["total_gb"],
                                               sum(e["size"] for e in plan["files"] + plan["companions"]) / 1e9,
                                               places=6)

    def test_menu_text_for_every_family(self):
        for mid in REAL_IDS:
            with self.subTest(mid):
                text = QT.menu_text(mid, self.PC, "cuda", rec="Maya-S24")
                self.assertIn("front list", text)
                self.assertIn("branch ", text)

class AliasBytesMatchTheFlow(unittest.TestCase):
    """The alias contract (REVIEW-RESULT 12-25, manager decision 1): a catalog key the table's alias maps to a
    flow key is the SAME file the setup already downloads by that key - the test fails when the two lists name
    different bytes for an aliased file.  The flow's manifest is tools/<family dir>/download.json (its entry may
    pin the files under a "folder" the catalog's paths carry as a prefix - the alias resolves the folder); qwen4's
    flow list is its catalog's own quants (tools/qwen4/models.json's released models - the same folder rule).
    The revisions may differ (a hub re-upload keeps the bytes) - what must match is every file's size and
    sha256."""

    MANIFESTS = {"qfn": "tools/qfn/download.json"}
    MODEL_MANIFESTS = {"qwen4": "tools/qwen4/models.json"}

    def test_every_aliased_file_names_the_same_bytes_in_both_lists(self):
        for mid, manifest_path in self.MANIFESTS.items():
            catalog = QT.load(mid)
            manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
            self._check(mid, catalog, manifest.get("quants") or {})
        for mid, manifest_path in self.MODEL_MANIFESTS.items():
            catalog = QT.load(mid)
            manifest = json.loads((ROOT / manifest_path).read_text(encoding="utf-8"))
            flow = {}
            for mm in (manifest.get("models") or {}).values():
                if mm.get("released"):
                    flow.update(mm.get("quants") or {})
            self._check(mid, catalog, flow)

    def _check(self, mid: str, catalog: dict, flow: dict):
        alias = (QT.table(mid) or {}).get("alias") or {}
        checked = 0
        for cat_key, flow_key in alias.items():
            entry = (catalog.get("quants") or {}).get(cat_key)
            m = flow.get(flow_key)
            if entry is None or m is None:
                self.fail(f"{mid}: alias {cat_key} -> {flow_key} has no entry in one of the two lists")
            checked += 1
            by_name = lambda files: {p.split("/")[-1]: v for p, v in files.items()}   # noqa: E731
            cat_files = by_name(entry.get("files") or {})
            man_files = by_name(m.get("files") or {})
            self.assertEqual(cat_files, man_files,
                             f"{mid}: {cat_key} and {flow_key} name different bytes for the same file "
                             "(the alias requires a byte-match; re-pin one of the two lists)")
        self.assertGreater(checked, 0, f"{mid}: no alias checked")


class GlimmerVerdictIsTheRuntime(unittest.TestCase):
    """REVIEW-RESULT F2 / manager decision 12-25: the runtime decides, not a list.  The one source is
    tools/glimmer/supported.py - it reads the verdict from the tree's own headers (maya::ggml_type_name +
    maya::block_geometry, the loader's gate, and maya::kernels::supported() in glimmer_linear.hpp) and holds
    BOTH published lists to it: all_quants.json's per-entry "runs" (the tree's state) and models.json's
    held_types (the pack menu's gate).  The parse is cross-checked against the COMPILED supported() with a
    CPU-only g++ probe (skipped when no host compiler), so a header edit that the parsers miss fails here."""

    @classmethod
    def setUpClass(cls):
        from glimmer import supported as GS
        cls.GS = GS

    def test_both_published_lists_agree_with_the_runtime_verdict(self):
        drift = self.GS.check()
        self.assertEqual(drift, [], "the published lists drift from the runtime's verdict:\n  " + "\n  ".join(drift))

    def test_the_parse_matches_the_compiled_supported(self):
        probed = self.GS.probe_ids()
        if probed is None:
            self.skipTest("no host compiler (g++/c++) - the parse stands alone")
        kernel, loader = probed
        self.assertEqual(self.GS.kernel_ids(), kernel,
                         "the supported() parse disagrees with the compiled supported()")
        self.assertEqual(self.GS.loader_ids(), loader,
                         "the loader-gate parse disagrees with the compiled loader gate")

    def test_a_file_whose_types_the_kernels_read_is_runnable_and_unheld(self):
        GS = self.GS
        catalog = GS._catalog()["quants"]
        held_files = {p for o in GS._menu()["held_types"].values()
                      if isinstance(o, dict) for p in (o.get("files") or {})}
        # (nc-gl-quant-types added IQ3_S / IQ3_XXS / IQ2_S / IQ2_XXS / BF16 to supported(): these came out)
        for key in ("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_XXS",
                    "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ4_XS",
                    "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q2_K_XL",
                    "unsloth/Muse-Glimmer-1.5-30B-GGUF:BF16"):
            with self.subTest(key):
                self.assertFalse(GS.missing(catalog[key]["types"]), f"{key}: types the kernels lack")
                self.assertEqual(catalog[key]["runs"]["cuda"], "yes")
                self.assertEqual(catalog[key]["runs"]["hip"], "yes")
        self.assertNotIn("Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", held_files)
        self.assertNotIn("Muse-Glimmer-1.5-30B-BF16.gguf", held_files)

    def test_a_file_whose_types_the_kernels_lack_is_listed_not_runnable_and_held(self):
        GS = self.GS
        catalog = GS._catalog()["quants"]
        # (ISTA's GSQ files carry IQ1_M / IQ1_S / Q2_K - no name / not in supported(): "not supported yet")
        for key in ("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ2_S",
                    "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF:IQ3_XXS"):
            with self.subTest(key):
                self.assertTrue(GS.missing(catalog[key]["types"]), f"{key}: nothing missing?")
                self.assertEqual(catalog[key]["runs"]["cuda"], "no")
                self.assertEqual(catalog[key]["runs"]["hip"], "no")
        # (NVFP4: the type is not in supported(), Blackwell-only - still held)
        self.assertTrue(GS.missing({"model": ["NVFP4"]}))
        held_files = {p for o in GS._menu()["held_types"].values()
                      if isinstance(o, dict) for p in (o.get("files") or {})}
        self.assertIn("Muse-Glimmer-1.5-30B-NVFP4.gguf", held_files)
        self.assertIn("dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf", held_files)
        # (what remains held is exactly NVFP4 and mmproj - every mmproj stays held: the text-only release's
        #  scope hold, not a type's)
        held_files = {p for o in GS._menu()["held_types"].values()
                      if isinstance(o, dict) for p in (o.get("files") or {})}
        self.assertTrue(all(("mmproj" in p) or ("NVFP4" in p) for p in held_files),
                        f"a held file is neither NVFP4 nor an mmproj: {sorted(held_files)}")


if __name__ == "__main__":
    unittest.main()