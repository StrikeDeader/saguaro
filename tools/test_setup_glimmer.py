"""tools/test_setup_glimmer.py - Muse Glimmer's setup side, checked without the model and without a card.

    python -m unittest tools.test_setup_glimmer

PLAN-glimmer GL1.6 (ref/PLAN-glimmer.md §§0/2/6, ref/DECISIONS-ken-glimmer.md Q5/Q16/Q17) + the 12-22 quant
menu (PLAN-nc-gl-quant-menu.md): the catalog's entries (the published files, the tree's revision pin, the menu's
six packs - each the model + the DFlash-2 drafter, no mmproj - the first screen and \"more published files\",
the held files the engine cannot read, the importable-as-published sets, no Saguaro-made quant), the menu (the
same entries on every PC - nothing hidden by a host class), the download notice and the license install (Q16),
and the sha pinning (Q5: a published file, pinned by revision and sha256, never re-quantized - the gate holds
every file the repo's tree has not pinned yet, and a pinned pack downloads and entries build).
The fit figures are the plan's pre-engine ones (ref/PLAN-glimmer.md §§3/6); the engine's --plan --json (GL1.1)
is the fit authority once it ships.

CPU only; no download, no engine, no card.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tools.glimmer import setup as GL  # noqa: E402
import saguaro as maya  # noqa: E402  (the setup's wiring: the menu entry, the gated offer, the config)
import maya_quants as Q  # noqa: E402
import families  # noqa: E402

CATALOG_TEXT = (ROOT / "tools" / "glimmer" / "models.json").read_text(encoding="utf-8")
README = (ROOT / "tools" / "glimmer" / "README.md").read_text(encoding="utf-8")


def unfilled() -> dict:
    """The catalog with the default pack's pins nulled (the synthetic unpinned catalog the gate's holding side
    and the entry's refusal are checked on): no name, size or sha256 on any of the pack's files."""
    cat = GL.catalog()
    for e in cat["packs"][cat["default_pack"]]["files"]:
        e.update({"name": None, "size": None, "sha256": None})
    return cat


def partly() -> dict:
    """The catalog with only the default pack's model pinned (a stand-in digest) and its drafter not: the
    synthetic half-pinned pack the gate's letting-through side is checked on."""
    cat = GL.catalog()
    files = cat["packs"][cat["default_pack"]]["files"]
    files[0].update({"name": "m.gguf", "size": 15690000000, "sha256": "a" * 64})
    for e in files[1:]:
        e.update({"name": None, "size": None, "sha256": None})
    return cat


class PinnedCatalogCase(unittest.TestCase):
    """Runs with a synthetic pinned catalog (GL.catalog patched); the real one is restored after."""

    def setUp(self):
        self._real = GL.catalog
        self.addCleanup(setattr, GL, "catalog", self._real)

    def use(self, cat: dict):
        GL.catalog = lambda: copy.deepcopy(cat)


class TestCatalogEntries(unittest.TestCase):
    def test_the_catalog_pins_the_repo_and_the_trees_revision(self):
        cat = GL.catalog()
        self.assertEqual(cat["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(cat["revision"], "916bf4e6737f6e99751310a7d4c569f21da516aa")
        # (the tree's own short pin is the revision's prefix: the GGUF rev the pinned template carries -
        #  tools/glimmer/README.md, GL0.1's fetch note)
        self.assertTrue(cat["revision"].startswith("916bf4e6737f"))
        self.assertIn("916bf4e6737f", README)
        self.assertIn(cat["revision"], CATALOG_TEXT)
        self.assertEqual(cat["name"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(cat["license"], "Apache-2.0 + the Muse Glimmer Usage Policy")

    def test_the_default_pack_is_the_q5_default(self):
        self.assertEqual(GL.default_pack_name(), "int4_q4_k")
        pack = GL.default_pack()
        self.assertEqual([e["role"] for e in pack], ["model", "drafter", "mmproj"])
        model = pack[0]
        self.assertEqual(model["name"], "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")   # (the tree's name, GL0.1's fetch note)
        self.assertEqual(model["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(model["revision"], GL.catalog()["revision"])
        self.assertTrue(model["revision"].startswith("916bf4e6737f"))
        # (ref/PLAN-glimmer.md §0: the model 15.69 GB, the DFlash-2 drafter Q4_K 1.88 GB; gl-pictures-141:
        #  the default pack also carries its mmproj, 1.66 GB, so it reads pictures and video)
        self.assertEqual([e["gb"] for e in pack], [15.69, 1.88, 1.66])
        # (the pack is pinned - the manager's pins: name, exact size and sha256 all there, so it downloads)
        for e in pack:
            self.assertTrue(GL.pinned(e), f"{e['role']} is not pinned")
            self.assertIsInstance(e["size"], int)
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")

    def test_the_menu_is_the_six_packs_first_screen_then_more(self):
        # (PLAN-nc-gl-quant-menu.md's first screen: Meta INT4 Q4_K (default), unsloth UD-Q5_K_M, ggml-org Q8_0;
        #  the rest under \"more published files\" - Q4_K_M, UD-Q5_K_XL, UD-Q6_K_XL)
        self.assertEqual(list(GL.packs()), ["int4_q4_k", "ud_q5_k_m", "q8_0", "q4_k_m", "ud_q5_k_xl", "ud_q6_k_xl"])
        self.assertEqual(GL.first_screen(), ["int4_q4_k", "ud_q5_k_m", "q8_0"])
        self.assertEqual(GL.more_packs(), ["q4_k_m", "ud_q5_k_xl", "ud_q6_k_xl"])
        self.assertEqual(sorted(GL.first_screen() + GL.more_packs()), sorted(GL.packs()))
        for pname in GL.packs():
            pack = GL.pack(pname)
            want = ["model", "drafter", "mmproj"] if pname == GL.default_pack_name() else ["model", "drafter"]
            self.assertEqual([e["role"] for e in pack["files"]], want,
                             f"{pname}: the default pack carries its mmproj, the others are model + drafter")
            for e in pack["files"]:
                self.assertTrue(GL.pinned(e), f"{pname}/{e['name']} is not pinned")
                self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")

    def test_main_and_drafter_sizes(self):
        # (the menu shows the main file's size with the drafter's beside it - PLAN-nc-gl-quant-menu.md 12-22)
        self.assertAlmostEqual(GL.main_gb("int4_q4_k"), 15.69, places=2)
        self.assertAlmostEqual(GL.drafter_gb("int4_q4_k"), 1.88, places=2)
        self.assertAlmostEqual(GL.main_gb("q8_0"), 29.61, places=2)
        self.assertAlmostEqual(GL.drafter_gb("q8_0"), 2.96, places=2)
        self.assertAlmostEqual(GL.main_gb("ud_q6_k_xl"), 26.25, places=2)

    def test_the_held_files_are_not_offered_and_not_importable(self):
        # (PLAN-nc-gl-quant-menu.md, updated 12-23 (PLAN-int-14w.md): nc-gl-quant-types merged - supported()
        #  now carries IQ2_XXS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / BF16, and the BF16 files and UD-IQ4_XS left
        #  the hold into others() - importable as published, the menu unchanged.  Still held: the remaining
        #  IQ2..IQ3 / Q2_K_XL / Q3_K_XL files (the 12-22 record of the group's types includes IQ2_XS 17 /
        #  IQ1_S 19 / MXFP4 39, which supported() still lacks; the per-file headers are not on record in the
        #  worktree), the NVFP4 files (Blackwell-only) and every mmproj (text only in this release) - pinned on
        #  record, offered nowhere, importable nowhere)
        held = GL.held()
        # (gl-pictures-141: the default pack's INT4 mmproj left the hold into the pack; the other
        #  mmprojs stay held)
        self.assertEqual({k: len(v["files"]) for k, v in held.items()},
                         {"ggml-org": 2, "unsloth": 12})
        held_names = {path for o in held.values() for path in o["files"]}
        offered_names = {e["name"] for e in GL.offered()}
        importable_names = {e["name"] for e in GL.importable()}
        self.assertFalse(held_names & offered_names, "a held file is offered")
        self.assertFalse(held_names & importable_names, "a held file is importable")
        self.assertEqual({n for n in offered_names if "mmproj" in n},
                         {"mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"},
                         "only the default pack's mmproj is offered")
        # (the files that returned on 12-23 are importable, pins unchanged from the hold's record)
        returned = {"Muse-Glimmer-1.5-30B-BF16.gguf", "dflash-Muse-Glimmer-1.5-30B-BF16.gguf",
                    "dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf", "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"}
        self.assertTrue(returned <= importable_names, "a returned file is not importable")
        self.assertFalse(returned & held_names, "a returned file is still held")
        # (the held pins are the [size, sha256] form, the manager's)
        for o in held.values():
            self.assertRegex(o["revision"], r"^[0-9a-f]{40}$")
            for path, pin in o["files"].items():
                self.assertIsInstance(pin, list)
                self.assertEqual(len(pin), 2)
                self.assertIsInstance(pin[0], int)
                self.assertRegex(pin[1], r"^[0-9a-f]{64}$", f"{path} is not a sha256 digest")

    def test_glimmer_is_never_the_default_q17(self):
        self.assertIs(GL.catalog()["never_default"], True)
        self.assertIn("extra model", GL.about())
        self.assertIn("never a default", GL.about())

    def test_no_saguaro_made_quant_q5(self):
        # (Q5: importable as published, never re-quantized - the catalog carries no quant recipe of its own:
        #  no bpw, no pack, nothing Saguaro made)
        forbidden = {"bpw", "pack", "packed", "quantize", "requant", "made"}
        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertNotIn(k, forbidden, f"the catalog carries a Saguaro-made-quant key {k!r}")
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(GL.catalog())
        # (every \"others\" repo is an external one - by its repo + revision - and its files are the manager's
        #  [size, sha256] pins: Saguaro made none of them, re-quantized none)
        self.assertEqual(sorted(GL.others()), ["ggml-org", "unsloth"])
        for key, o in GL.others().items():
            self.assertIn("repo", o, f"{key} names no repo")
            self.assertRegex(o["revision"], r"^[0-9a-f]{40}$", f"{key} names no full revision")
            self.assertTrue(o["files"], f"{key} lists no files")
            for path, pin in o["files"].items():
                self.assertIsInstance(pin, list, f"{key}/{path} is not a [size, sha256] pin")
                self.assertEqual(len(pin), 2, f"{key}/{path} is not a [size, sha256] pin")
                size, sha = pin
                self.assertIsInstance(size, int)
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$", f"{key}/{path} is not a sha256 digest")

    def test_the_importable_files_are_the_published_ones_q5(self):
        # (Q5: importable as published - --import-model matches a local copy by size and sha256 against every
        #  published GGUF the engine can read: every pack's two files and the ggml-org / unsloth files, each
        #  pinned.  nc-gl-quant-types merged 12-23 (PLAN-int-14w.md) and returned the BF16 files and UD-IQ4_XS
        #  from the hold into others; the still-held files are not importable.)
        imp = GL.importable()
        # (+1: the default pack's mmproj, gl-pictures-141)
        self.assertEqual(len(imp), 2 * len(GL.packs()) + 1
                         + len(GL.others()["ggml-org"]["files"]) + len(GL.others()["unsloth"]["files"]))
        for e in imp:
            self.assertEqual(set(e), {"name", "size", "sha256", "repo", "revision"})
            self.assertIsInstance(e["size"], int)
            self.assertGreater(e["size"], 0)
            self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")
        named = {(e["repo"], e["name"]) for e in imp}
        self.assertIn(("meta-models/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), named)
        self.assertIn(("ggml-org/Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-Q8_0.gguf"), named)

    def test_the_license_files_and_the_notice_q16(self):
        self.assertEqual(GL.license_files(), ["LICENSE", "USAGE_POLICY.md"])
        lines = GL.notice().split("\n")
        self.assertEqual(len(lines), 2, "the notice is two lines (Q16)")
        self.assertIn("Usage Policy", lines[0])
        self.assertIn("under 18", lines[1])


class TestMenuOffer(unittest.TestCase):
    def test_the_four_hosts(self):
        self.assertEqual(sorted(GL.hosts()), ["mac", "mangonel", "mortar", "paul"])

    def test_the_host_profiles_are_the_plans(self):
        # (ref/PLAN-glimmer.md §6 + families/qwen4.py's HARDWARE: mangonel 4x T4, mortar the 9070 XT, Paul the P40,
        #  the Mac the M2 Max 32 GB)
        h = GL.hosts()
        self.assertEqual(h["mangonel"]["cards"], [15.0] * 4)
        self.assertEqual((h["mangonel"]["ram_gb"], h["mangonel"]["backend"], h["mangonel"]["arch"]),
                         (251, "cuda", "sm_75"))
        self.assertEqual((h["mortar"]["cards"], h["mortar"]["ram_gb"], h["mortar"]["backend"],
                          h["mortar"]["arch"]), ([16.0], 96, "hip", "gfx1201"))
        self.assertEqual((h["paul"]["cards"], h["paul"]["backend"], h["paul"]["arch"]), ([24.0], "cuda", "sm_61"))
        self.assertEqual((h["mac"]["cards"], h["mac"]["backend"], h["mac"]["arch"]), ([24.0], "metal", "apple"))

    def test_the_menu_is_the_same_on_every_pc(self):
        # (PLAN-nc-gl-quant-menu.md: the same entries on every PC - nothing hidden by a host class; the old
        #  per-host \"extra\" offer (Q8_0 on mangonel only) is gone: Q8_0 is a pack now, offered to all)
        for host in GL.hosts():
            self.assertNotIn("extra", GL.hosts()[host], f"{host}: per-host extras are gone (12-22 menu)")
            self.assertNotIn("extra", GL.fit(host))
        offered = GL.offered()
        q8 = [e for e in offered if e["repo"] == "ggml-org/Muse-Glimmer-1.5-30B-GGUF"
              and e["name"].endswith("-Q8_0.gguf")]
        self.assertEqual({e["name"] for e in q8}, {"Muse-Glimmer-1.5-30B-Q8_0.gguf",
                                                   "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"})
        self.assertEqual(sorted(GL.others()), ["ggml-org", "unsloth"])

    def test_every_pc_is_offered_every_pack_and_the_licenses(self):
        off = GL.offered()
        roles = [e["role"] for e in off]
        for pname in GL.packs():
            for role in ("model", "drafter"):
                self.assertIn(role, roles, f"{pname}: no {role} offered")
        self.assertEqual(roles.count("model"), len(GL.packs()))
        self.assertEqual(roles.count("drafter"), len(GL.packs()))
        self.assertEqual(roles.count("license"), 2, "LICENSE + USAGE_POLICY.md (Q16)")
        self.assertEqual(roles.count("mmproj"), 1, "only the default pack's mmproj (gl-pictures-141)")
        self.assertEqual(len(off), 2 * len(GL.packs()) + 3)

    def test_an_unknown_pack_or_host_is_refused(self):
        with self.assertRaises(KeyError):
            GL.pack("nowhere")
        with self.assertRaises(KeyError):
            GL.fit("nowhere")


class TestShaPinning(PinnedCatalogCase):
    def test_the_gate_holds_a_pack_that_is_not_pinned(self):
        # (synthetic: the tree has not pinned the default pack - the gate holds both files and nothing of it
        #  downloads; the real catalog's pins are checked in the entry-builds test below.)
        self.use(unfilled())
        self.assertEqual(GL.downloadable(GL.default_pack_name()), [])
        self.assertEqual(GL.download_gb(GL.default_pack_name()), 0.0)
        self.assertEqual(GL.unpinned(GL.pack_files(GL.default_pack_name())), ["model", "drafter", "mmproj"])

    def test_entry_refuses_while_the_pack_is_unpinned(self):
        self.use(unfilled())
        with self.assertRaises(ValueError) as cm:
            GL.entry(GL.default_pack_name())
        self.assertIn("pins are not filled", str(cm.exception))
        self.assertIn("meta-models/Muse-Glimmer-1.5-30B-GGUF", str(cm.exception))

    def test_pinned_needs_the_name_the_size_and_the_sha(self):
        good = {"role": "model", "name": "m.gguf", "size": 15690000000, "sha256": "a" * 64}
        self.assertTrue(GL.pinned(good))
        self.assertFalse(GL.pinned({**good, "name": None}))
        self.assertFalse(GL.pinned({**good, "size": None}))
        self.assertFalse(GL.pinned({**good, "size": 0}))
        self.assertFalse(GL.pinned({**good, "sha256": None}))
        self.assertFalse(GL.pinned({**good, "sha256": "A" * 64}))       # (uppercase: not the digest's form)
        self.assertFalse(GL.pinned({**good, "sha256": "a" * 63}))
        self.assertFalse(GL.pinned({**good, "sha256": "z" * 64}))
        # (the license files are exempt: they come down by name, the house's LICENSE handling)
        self.assertTrue(GL.pinned({"role": "license", "name": "LICENSE", "size": None, "sha256": None}))

    def test_a_pinned_file_downloads_and_an_unpinned_one_is_held(self):
        # (synthetic: the default pack's model pinned with a stand-in digest, its drafter not - the gate lets
        #  the model through, holds the drafter, and the licenses come down by name)
        self.use(partly())
        self.assertEqual(GL.unpinned(GL.pack_files(GL.default_pack_name())), ["drafter", "mmproj"])
        got = [(e["role"], e["name"]) for e in GL.downloadable(GL.default_pack_name())]
        self.assertEqual(got, [("model", "m.gguf")])
        self.assertAlmostEqual(GL.download_gb(GL.default_pack_name()), 15.69, places=2)

    def test_the_real_packs_are_pinned_and_the_entries_build(self):
        # (the real catalog: every pack is pinned - the manager's pins - so every pack downloads, and the entry
        #  the setup's offer_download reads builds from it; the default pack from Meta's repo, the Q8_0 pack from
        #  ggml-org's own revision, its source recorded per file)
        m = GL.entry("int4_q4_k")
        self.assertEqual(m["repo"], "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(m["revision"], GL.catalog()["revision"])
        self.assertEqual(set(m["files"]), {"Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                                           "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                                           "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"})
        self.assertEqual(m["sha256"]["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
                         "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91")
        self.assertEqual(m["sources"]["Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"],
                         ("meta-models/Muse-Glimmer-1.5-30B-GGUF", GL.catalog()["revision"]))
        self.assertAlmostEqual(m["download_gb"], 19.23, places=2)
        self.assertEqual(m["license_files"], ["LICENSE", "USAGE_POLICY.md"])
        self.assertEqual(m["notice"], GL.notice())
        q8 = GL.entry("q8_0")
        self.assertEqual(q8["repo"], "ggml-org/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(q8["sources"]["Muse-Glimmer-1.5-30B-Q8_0.gguf"],
                         ("ggml-org/Muse-Glimmer-1.5-30B-GGUF", "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa"))
        self.assertAlmostEqual(q8["download_gb"], 32.57, places=2)
        for pname in GL.packs():
            self.assertEqual(len(GL.downloadable(pname)), len(GL.packs()[pname]["files"]),
                             f"{pname}: the gate holds a pinned pack")

    def test_the_entry_url_carries_the_folder(self):
        # (the download URL offer_download builds: the entry through saguaro.py file_url - the menu packs that draw
        #  their DFlash-2 drafter from unsloth's dflash/ subfolder, so the entry's source_folders must carry it or
        #  the URL 404s (the same fix NC.entry() took, setup-nc-gl-offer review finding 1); the top-level packs'
        #  files stay at the top)
        m = maya.glimmer_entry("ud_q5_k_m")
        unsloth = ("https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF"
                   f"/resolve/{GL.pack('ud_q5_k_m')['files'][1]['revision']}")
        self.assertEqual(m["source_folders"]["dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"], "dflash")
        self.assertEqual(maya.file_url(m, "Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf"),
                         unsloth + "/Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf")
        self.assertEqual(maya.file_url(m, "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
                         unsloth + "/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf")
        flat = maya.glimmer_entry("int4_q4_k")
        self.assertEqual(flat["source_folders"]["dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"], "")
        self.assertEqual(maya.file_url(flat, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
                         "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
                         f"/resolve/{GL.catalog()['revision']}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

    def test_the_url_is_the_pinned_revision(self):
        e = GL.default_pack()[0]
        self.assertEqual(GL.url(e), "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
                                    f"/resolve/{GL.catalog()['revision']}/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertTrue(GL.catalog()["revision"].startswith("916bf4e6737f"))   # (the tree's short pin)


class TestNoticeAndLicenses(unittest.TestCase):
    def test_the_licenses_install_next_to_the_model_q16(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "repo"
            src.mkdir()
            (src / "LICENSE").write_text("Apache-2.0 text", encoding="utf-8")
            (src / "USAGE_POLICY.md").write_text("the policy", encoding="utf-8")
            model = Path(t) / "models" / "Muse-Glimmer-1.5-30B-INT4-Q4_K"
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual(sorted(p.name for p in model.iterdir()), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual((model / "LICENSE").read_text(encoding="utf-8"), "Apache-2.0 text")
            # (again: the same files, no second copy's worth of trouble)
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE", "USAGE_POLICY.md"])
            self.assertEqual(sorted(p.name for p in model.iterdir()), ["LICENSE", "USAGE_POLICY.md"])
            # (a source missing a file installs what it has; the download brings the rest)
            (src / "USAGE_POLICY.md").unlink()
            self.assertEqual(GL.install_licenses(model, src), ["LICENSE"])

    def test_the_notice_is_what_the_download_shows(self):
        self.assertEqual(GL.notice(), "\n".join(GL.catalog()["notice"]))
        self.assertIn("Apache-2.0", GL.notice())


class TestFit(unittest.TestCase):
    def test_the_models_own_figures_are_the_plans(self):
        # (ref/PLAN-glimmer.md §3: the weights a decode step reads, the drafter, the streamed tower, the K/V a
        #  conversation holds, the trained context)
        self.assertEqual(GL.WEIGHTS_GIB, 13.89)       # (14.92 GB on the card, the embedding in host RAM)
        self.assertEqual(GL.EMBED_GIB, 0.70)
        self.assertEqual(GL.DRAFTER_GIB, 1.74)        # (1.87 GB)
        self.assertEqual(GL.MMPROI_GIB, 1.55)         # (1.66 GB, streamed per encode - Q9; not downloaded in
                                                     #  this release: text only)
        self.assertEqual(GL.KV_GIB_PER_M, 4.06)       # (INT4 g32 as trained, Q3: 4,160 B a token)
        self.assertEqual(GL.LOCAL_RING_MB, 82)
        self.assertEqual(GL.CONTEXT_MAX, 1048576)

    def test_the_per_host_fit_is_the_plans(self):
        # (ref/PLAN-glimmer.md §6's table: TP4 3.47 GiB a card on mangonel, 12.80 with the CPU slice on mortar,
        #  13.89 + the drafter on Paul's P40, 14.60 mapped on the Mac.  The menu is the same on every PC now -
        #  the per-host \"extra\" lists are gone (PLAN-nc-gl-quant-menu.md))
        f = {h: GL.fit(h) for h in GL.hosts()}
        self.assertEqual(f["mangonel"]["weights_gib"], 3.47)
        self.assertEqual(f["mortar"]["weights_gib"], 12.80)
        self.assertEqual(f["paul"]["weights_gib"], 13.89)
        self.assertEqual(f["mac"]["weights_gib"], 14.60)
        for h, x in f.items():
            self.assertTrue(x["planner"], f"{h}: the fit is the engine's --plan once it ships (GL1.1)")
            self.assertIn("said", x)
            self.assertNotIn("extra", x, f"{h}: per-host extras are gone (12-22 menu)")

    def test_the_engine_is_named_and_is_the_planner(self):
        # (the tip's direct-constants test, restored as REVIEW-RESULT nit 3 asked: the menu's rewrite asserted the
        #  same subjects through the config and fit()'s planner flag, but the constants themselves were untested)
        self.assertEqual(GL.ENGINE, {"target": "saguaro-model", "exe": "saguaro-model", "planner": True})
        self.assertEqual(GL.FAMILY, "glimmer")
        self.assertEqual(GL.NAME, "Muse-Glimmer-1.5-30B")


class TestHostConfig(unittest.TestCase):
    def test_the_model_host_serves_it(self):
        from serve import model_host
        c = GL.host_config("/opt/llm/models/Muse-Glimmer-1.5-30B", "/opt/llm/saguaro/build/saguaro-model", [0, 1, 2, 3])
        self.assertTrue(model_host.is_model_host(c))
        self.assertEqual((c["family"], c["tokenizer"], c["model_name"]), ("glimmer", "gguf", "Muse-Glimmer-1.5-30B"))
        # (the paths as the platform renders them: str(Path / name), backslashes on Windows)
        self.assertTrue(c["pack"].endswith(str(Path("/") / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")))
        self.assertTrue(c["mtp_pack"].endswith(str(Path("/") / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")))
        self.assertEqual((c["devices"], c["max_context"], c["parallel"]), ([0, 1, 2, 3], 1048576, 2))
        self.assertEqual(c["draft"], GL.DRAFT)                # (the host's --draft defaults to 0)
        args = model_host.host_args(c)
        self.assertEqual(args[:2], ["/opt/llm/saguaro/build/saguaro-model", "--serve"])
        for flag, val in (("--family", "glimmer"), ("--mtp", c["mtp_pack"]), ("--devices", "0,1,2,3"),
                          ("--max-context", "1048576"), ("--parallel", "2"), ("--draft", str(GL.DRAFT))):
            self.assertEqual(args[args.index(flag) + 1], val, flag)
        self.assertNotIn("--kv-window", args)                 # (the host's own window)
        self.assertNotIn("devices", GL.host_config("/m", "/x/saguaro-model"))   # (absent: every visible card)
        solo = GL.host_config("/m", "/x/saguaro-model", files={"model": "a.gguf"})
        self.assertNotIn("mtp_pack", solo)
        self.assertNotIn("draft", solo)
        import maya_quants as Q
        self.assertEqual(Q.family_of(c), "glimmer")


class TestAbout(unittest.TestCase):
    def test_the_model_row_names_the_model_its_engine_and_its_place(self):
        a = GL.about()
        self.assertIn("Muse-Glimmer-1.5-30B", a)
        self.assertIn("saguaro-model", a)
        self.assertIn("extra model", a)                       # (Q17)
        self.assertIn("Apache-2.0", a)
        self.assertIn("USAGE_POLICY.md", a)
        self.assertIn("reads pictures and video", a)          # (gl-pictures-141: the default pack's mmproj)
        self.assertIn("vision tower", a)
        self.assertIn("more published files", a)              # (the menu's last entry)
        # (the Mac figures, measured on an M2 Max 32 GB - PLAN-glimmer-setup-mac-142 step 2; the speeds name
        #  their prompts, PLAN-glimmer-mac-fixes-143 step 4)
        self.assertIn("17.4 of 17.8 GB", a)
        self.assertIn("code at 44", a)
        self.assertIn("prose at 19", a)
        self.assertIn("500-660-token prompts", a)
        self.assertIn("54 on one short code answer", a)
        self.assertIn("109-112 tokens/s", a)
        self.assertIn("Apple Silicon", a)


class TestMacFit(unittest.TestCase):
    """families.glimmer's Metal fit: the plan's own figures (tools/glimmer/setup.py's, the single source) in
    GiB against the Mac's working set, the measured footprint's decimal GB apart from them - the measured 17.4
    of 17.8 GB at 256K on a 32 GB Mac, and the contexts each Mac's GPU working set (0.85 of its unified
    memory) backs - a 16 GB Mac fits none, and is warned and asked rather than refused
    (PLAN-glimmer-setup-mac-142 steps 1-2, PLAN-glimmer-mac-fixes-143 step 1)."""

    def test_the_measured_need(self):
        from families import glimmer as G
        self.assertAlmostEqual(G.metal_need_gib(262144), 17.5, places=1)
        self.assertEqual(G.METAL_MEASURED_USED_GB, 17.4)             # (decimal GB - macOS's footprint's unit)
        self.assertEqual(G.METAL_MEASURED_WORKING_SET_GB, 17.8)
        self.assertTrue(G.metal_fit(27.2, 262144)["runs"])      # (32 GB: 0.85 * 32)
        self.assertFalse(G.metal_fit(13.6, 32768)["runs"])      # (16 GB: 0.85 * 16, even the smallest context)

    def test_the_need_is_the_plans_figures_not_a_second_table(self):
        # (PLAN-glimmer-mac-fixes-143 step 1: the need comes from the planner's own numbers - the plan's
        #  section-3 figures in tools/glimmer/setup.py, the single source.  A figure changed there moves the
        #  fit here; the family's module keeps no table of its own.)
        from families import glimmer as G
        with patch.object(GL, "KV_GIB_PER_M", 8.12):
            self.assertAlmostEqual(G.metal_need_gib(262144), 18.5387, places=3)
        with patch.object(GL, "WEIGHTS_GIB", 20.0):
            self.assertAlmostEqual(G.metal_need_gib(32768), 22.6531, places=3)
        with patch.object(GL, "LOCAL_RING_MB", 164):
            self.assertAlmostEqual(G.metal_need_gib(262144), 17.5545, places=3)

    def test_the_fit_keeps_gib_and_gb_apart(self):
        # (the need and the working set are GiB; the measured footprint's GB is decimal - the fit's line names
        #  its own unit, GiB, and never calls a GiB figure GB)
        from families import glimmer as G
        why = G.metal_fit(27.2, 262144)["why"]
        self.assertIn("GiB", why)
        self.assertNotIn(" GB", why)

    def test_contexts_by_mac_size(self):
        from families import glimmer as G
        self.assertEqual(G.metal_contexts(13.6), [32768])       # (16 GB: the smallest, warned and asked)
        self.assertEqual(G.metal_context(13.6), 32768)
        self.assertEqual(G.metal_context(27.2), 262144)         # (32 GB: the measured context)
        self.assertEqual(G.metal_context(54.4), 262144)         # (64 GB: still the measured one)
        self.assertIn(131072, G.metal_contexts(27.2))
        self.assertNotIn(1048576, G.metal_contexts(27.2))       # (beyond the measured context)

    def test_pack_gates_the_fit(self):
        # (the fit prices the chosen pack, not only INT4 Q4_K: Q8_0's 29.6 GB main file does not fit a
        #  32 GB Mac's 27.2 GB working set at any context, INT4 Q4_K does at 256K)
        from families import glimmer as G
        self.assertTrue(G.metal_fit(27.2, 262144, pack="int4_q4_k")["runs"])
        self.assertFalse(G.metal_fit(27.2, 32768, pack="q8_0")["runs"])
        self.assertIn("q8_0", G.metal_fit(27.2, 32768, pack="q8_0")["why"])
        self.assertEqual(G.metal_contexts(27.2, pack="q8_0"), [32768])   # (the smallest, warned and asked)
        self.assertEqual(G.metal_contexts(27.2, pack="int4_q4_k")[-1], 262144)


class TestMacSetup(unittest.TestCase):
    """set_up_glimmer on a Mac: the Metal build, one conversation, the contexts that fit, no picture
    reader, and a config with backend metal - on 16, 32 and 64 GB, and an update of the config written."""

    def setUp(self):
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def run_mac(self, ram: float, prev: dict | None = None, **kw):
        ws = 0.85 * ram
        exe = Path(tempfile.mkdtemp()) / "build-metal" / "saguaro-model"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("")
        written = []
        def write_cfg(a, pc, meta, d, pack, files, ctx, par, models, prev=None, vision_exe=None):
            cfg = {"engine": "model-host", "family": "glimmer", "backend": pc.get("backend"),
                   "pack": pack, "max_context": ctx, "parallel": par, "vision_exe": vision_exe,
                   "installer": {"family": "glimmer", "quant": pack}}
            written.append(cfg)
            return Path(tempfile.mkdtemp()) / "saguaro-muse-glimmer-1.5-30b.json"
        files = {"model": Path("/m/model.gguf"), "drafter": Path("/m/drafter.gguf"),
                 "mmproj": Path("/m/mmproj.gguf")}
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with patch.object(maya, "check_pc", return_value={"backend": "metal",
                       "gpus": [{"index": 0, "name": "Apple M2 Max", "vram_gb": ws}]}) as check, \
                 patch.object(maya, "choose_glimmer_pack", return_value="int4_q4_k"), \
                 patch.object(maya, "models_folder", return_value=t / "models"), \
                 patch.object(maya, "glimmer_dir", return_value=t / "models" / maya.GLIMMER), \
                 patch.object(maya, "tools_step", return_value=t), \
                 patch.object(maya, "build_step", return_value={"backend": "metal"}) as build, \
                 patch.object(maya, "MODEL_HOST_EXE", exe), \
                 patch.object(maya, "glimmer_vision_reader", side_effect=AssertionError("no reader on a Mac")) \
                 as reader, \
                 patch.object(maya, "glimmer_model_step", return_value=files) as model_step, \
                 patch.object(maya, "write_config_glimmer", side_effect=write_cfg) as write, \
                 patch.object(maya, "setup_plan_check", side_effect=lambda a, p, *a2, **k: p), \
                 patch.object(maya, "ask", side_effect=lambda q, opts, default, yes:
                              "y" if opts == ["y", "n"] else default) as ask:
                base = dict(model=maya.GLIMMER, model_dir=None, models_dir=None, backend="metal", yes=True,
                            port=None, host=None, api_key=None, env=[], parallel=None, context=None,
                            rebuild=False)
                base.update(kw)
                args = SimpleNamespace(**base)
                path = maya.set_up_glimmer(args, prev or {})
        return written, {"check": check, "build": build, "reader": reader, "write": write, "ask": ask,
                         "model_step": model_step}

    def test_mac_16_32_64_gb(self):
        for ram, ctx in ((16.0, 32768), (32.0, 262144), (64.0, 262144)):
            written, calls = self.run_mac(ram)
            self.assertEqual(len(written), 1, ram)
            cfg = written[0]
            self.assertEqual((cfg["backend"], cfg["max_context"], cfg["parallel"]), ("metal", ctx, 1), ram)
            self.assertIsNone(cfg["vision_exe"])                 # (no picture reader on a Mac)
            self.assertEqual(calls["build"].call_args.args[3], maya.MODEL_HOST_TARGET)
            calls["reader"].assert_not_called()
            # (32/64 GB fit: no question; 16 GB: warned and asked - --yes answers it, never a refusal)
            yn = sum(1 for c in calls["ask"].call_args_list if c.args[1] == ["y", "n"])
            self.assertEqual(yn, 0 if ram >= 32 else 1, ram)

    def test_mac_context_cap_and_parallel_one(self):
        # (--context beyond the measured cap and a --parallel / previous config's parallel are not taken
        #  verbatim on a Mac: the largest offered context, one conversation)
        written, _ = self.run_mac(32.0, context=1048576)
        self.assertEqual((written[0]["max_context"], written[0]["parallel"]), (262144, 1))
        written, _ = self.run_mac(16.0, context=131072, prev={"parallel": 4})
        self.assertEqual((written[0]["max_context"], written[0]["parallel"]), (32768, 1))
        written, _ = self.run_mac(32.0, parallel=4)
        self.assertEqual(written[0]["parallel"], 1)

    def test_mac_offers_no_mmproj_to_download(self):
        # (PLAN-glimmer-mac-fixes-143 step 2: pictures are refused on the Mac, so the model step is told
        #  metal - the entry it offers carries no mmproj, and the ~2 GB picture file is never downloaded there)
        _, calls = self.run_mac(32.0)
        self.assertTrue(calls["model_step"].call_args.args[3])
        _, calls = self.run_mac(16.0)
        self.assertTrue(calls["model_step"].call_args.args[3])

    def test_the_context_menu_says_no_expert_cache(self):
        # (PLAN-glimmer-mac-fixes-143 step 3: Glimmer is dense and has no expert cache - its context question
        #  gets its own words, never the default line's "takes VRAM from the expert cache", which is the MoE
        #  families' line)
        seen = []
        real = maya.choose_context

        def spy(a, prev_ctx, contexts, recommended=None, extra=None, intro=None, cap_to_contexts=False):
            seen.append(intro)
            return real(a, prev_ctx, contexts, recommended, extra, intro, cap_to_contexts)

        with patch.object(maya, "choose_context", side_effect=spy):
            self.run_mac(32.0)
            self.run_mac(16.0)
        self.assertTrue(seen)
        for intro in seen:
            self.assertEqual(intro, maya.GLIMMER_CONTEXT_INTRO)
            self.assertNotIn("expert cache", " ".join(intro))

    def test_mac_update_keeps_the_config(self):
        written, _ = self.run_mac(32.0)
        written2, _ = self.run_mac(32.0, prev=written[0])
        self.assertEqual(len(written2), 1)
        self.assertEqual((written2[0]["backend"], written2[0]["max_context"]), ("metal", 262144))

    def test_metal_modelhost_build_line(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            stamp = t / "MAYA-BUILD.json"
            confs, builds = [], []
            with patch.object(maya, "pick_cmake", return_value="cmake"), \
                 patch.object(maya, "metal_cpp_step", return_value=t / "metal-cpp"), \
                 patch.object(maya, "cmake_steps", side_effect=lambda conf, build, *a, **k:
                              confs.append(conf) or builds.append(build) or 0), \
                 patch.object(maya, "clean_build_start", return_value=False), \
                 patch.object(maya, "clean_build_done", lambda *a, **k: None), \
                 patch.object(maya, "read_json", return_value={}), \
                 patch.object(maya.BS, "compute_stamp", return_value="stamp"), \
                 patch.object(maya, "BUILD", t), patch.object(maya, "STAMP", stamp), \
                 patch.object(maya, "MODEL_HOST_EXE", t / "saguaro-model"), \
                 patch.object(maya, "maya_version", return_value="test"):
                meta = maya.compile_engine_metal_modelhost(Path("/llama"), "src")
            self.assertIn("-DMAYA_KERNELS_METAL=ON", confs[0])
            self.assertIn("-DMAYA_ENABLE_METAL=OFF", confs[0])   # (a GLM build's cache must not leak in: CMakeLists
            self.assertNotIn("-DMAYA_ENABLE_METAL=ON", confs[0])   #  returns early on it, before the kernels section)
            self.assertIn(f"-DMETAL_CPP_DIR={t / 'metal-cpp'}", confs[0])
            self.assertEqual(builds[0][builds[0].index("--target") + 1], "saguaro-model")
            self.assertEqual(meta["targets"], ["saguaro-model"])

    def test_refresh_engine_rebuilds_the_metal_model_host(self):
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t) / "saguaro-model"
            (Path(t) / "llama" / "ggml").mkdir(parents=True)
            (Path(t) / "llama" / "ggml" / "CMakeLists.txt").write_text("")
            with patch.object(maya, "MODEL_HOST_EXE", exe), \
                 patch.object(maya, "version_engine_targets", return_value={exe.resolve(): maya.MODEL_HOST_TARGET}), \
                 patch.object(maya, "refresh_metal_inputs", lambda cfg: None), \
                 patch.object(maya, "read_json", return_value={"backend": "metal", "src": "old",
                                                               "llama": str(Path(t) / "llama"),
                                                               "targets": []}), \
                 patch.object(maya.S, "source_hash", return_value="new"), \
                 patch.object(maya, "compile_engine_metal_modelhost", return_value={}) as build, \
                 patch.object(maya, "compile_engine_metal", side_effect=AssertionError("maya-metal")):
                maya.refresh_engine({"exe": str(exe), "backend": "metal"})
            build.assert_called_once()

    def test_rebuild_engine_target_metal_model_host(self):
        # (--update's stamp-clean path: a stale saguaro-model.stamp rebuilds the model host, not GLM's
        #  maya-metal - rebuild_engine_target's Metal branch dispatches on the target, as refresh_engine does)
        llama = Path(tempfile.mkdtemp())
        (llama / "ggml").mkdir()
        (llama / "ggml" / "CMakeLists.txt").write_text("")
        with patch.object(maya, "compile_engine_metal_modelhost", return_value={}) as host, \
                patch.object(maya, "compile_engine_metal", side_effect=AssertionError("maya-metal")):
            maya.rebuild_engine_target({}, {}, "metal", "src", llama, maya.MODEL_HOST_TARGET)
        host.assert_called_once_with(llama, "src", soft=True, clean=True)
        with patch.object(maya, "compile_engine_metal", return_value={}) as metal, \
                patch.object(maya, "compile_engine_metal_modelhost", side_effect=AssertionError("model host")):
            maya.rebuild_engine_target({}, {}, "metal", "src", llama, "maya-metal")
        metal.assert_called_once_with(llama, "src", soft=True, target="maya-metal", clean=True)

    def test_build_step_metal_model_host_reconfigures_after_a_glm_build(self):
        # (build-metal's cache left MAYA_ENABLE_METAL=ON by GLM: the src/target shortcut must not return the
        #  stale model host - it reconfigures with MAYA_KERNELS_METAL; with the kernels cache it skips)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            exe = t / "saguaro-model"
            exe.write_text("")
            stamp = t / "MAYA-BUILD.json"
            stamp.write_text(json.dumps({"backend": "metal", "src": "abc",
                                         "targets": ["saguaro-model", "maya-metal"]}))
            args = SimpleNamespace(rebuild=False)
            with patch.object(maya, "BUILD", t), patch.object(maya, "STAMP", stamp), \
                    patch.object(maya, "MODEL_HOST_EXE", exe), \
                    patch.object(maya.S, "source_hash", return_value="abc"), \
                    patch.object(maya, "compile_engine_metal_modelhost", return_value={}) as host, \
                    patch.object(maya, "compile_with_migration",
                                 side_effect=lambda cfg, meta, backend, src, llama, target, fn: fn()):
                (t / "CMakeCache.txt").write_text("MAYA_ENABLE_METAL:BOOL=ON\nMAYA_KERNELS_METAL:BOOL=OFF\n")
                self.assertEqual(maya.build_step(args, {"backend": "metal"}, Path("/llama"),
                                                 maya.MODEL_HOST_TARGET), {})
                host.assert_called_once_with(Path("/llama"), "abc", clean=False)
                host.reset_mock()
                (t / "CMakeCache.txt").write_text("MAYA_ENABLE_METAL:BOOL=OFF\nMAYA_KERNELS_METAL:BOOL=ON\n")
                self.assertEqual(maya.build_step(args, {"backend": "metal"}, Path("/llama"),
                                                 maya.MODEL_HOST_TARGET),
                                 {"backend": "metal", "src": "abc", "targets": ["saguaro-model", "maya-metal"]})
                host.assert_not_called()


def gl_args(**kw):
    """The setup's `a` for the wiring tests: the fields model_option and write_config_glimmer read."""
    base = dict(model=None, nc_geometry=None, mm3_quant=None, model_dir=None, models_dir=None,
                backend="cuda", yes=True, port=None, host=None, api_key=None, env=[], parallel=None,
                context=None, download_model=False, no_vision=False, gpus=None, gpu=None, llama_dir=None)
    base.update(kw)
    return SimpleNamespace(**base)


class TestSetupWiring(unittest.TestCase):
    """saguaro.py's side of Muse Glimmer (setup-nc-gl-offer part 3, adapted to the 12-22 menu,
    PLAN-nc-gl-quant-menu.md): the model question's entry, the catalog's gate through glimmer_entry(pack), the config
    write_config_glimmer writes (GL.host_config() with the setup's envelope around it, the pack in the installer
    record), and setup_family's reading of a written config.  CPU only: no engine, no card, no download."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def test_the_model_question_carries_the_family(self):
        self.assertIn("glimmer", maya.FAMILIES)
        self.assertEqual(maya.FAMILY_SHOWN["glimmer"], "Muse Glimmer 1.5 30B")
        self.assertEqual(maya.GLIMMER, "Muse-Glimmer-1.5-30B")
        self.assertEqual(families.ids_map()["Muse-Glimmer-1.5-30B"], "glimmer")

    def test_model_option_sets_the_model(self):
        for name in ("glimmer", "muse-glimmer-1.5-30b", "Muse-Glimmer-1.5-30B"):
            a = gl_args(model=name)
            self.assertIsNone(maya.model_option(a))
            self.assertEqual(a.model, maya.GLIMMER)

    def test_the_entry_is_the_default_pack(self):
        m = maya.glimmer_entry(GL.default_pack_name())
        self.assertEqual(sorted(m["files"]), sorted(e["name"] for e in GL.default_pack()))
        self.assertAlmostEqual(m["download_gb"], sum(e["size"] for e in GL.default_pack()) / 1e9, places=3)
        self.assertEqual(m["format"], "glimmer-gguf")

    def test_the_mac_entry_leaves_the_mmproj_out(self):
        # (PLAN-glimmer-mac-fixes-143 step 2: pictures are refused on the Mac, so the setup downloads no
        #  picture file there - the Mac's offer is the model + the drafter and download_gb is what the Mac
        #  fetches; a PC's offer still carries the pack's mmproj)
        m = maya.glimmer_entry(GL.default_pack_name(), metal=True)
        full = maya.glimmer_entry(GL.default_pack_name())
        mm = [e["name"] for e in GL.default_pack() if e["role"] == "mmproj"]
        self.assertEqual(len(mm), 1)
        self.assertNotIn(mm[0], m["files"])
        self.assertNotIn(mm[0], m["sha256"])
        self.assertEqual(sorted(m["files"]),
                         sorted(e["name"] for e in GL.default_pack() if e["role"] != "mmproj"))
        self.assertAlmostEqual(m["download_gb"],
                               sum(e["size"] for e in GL.default_pack() if e["role"] != "mmproj") / 1e9, places=3)
        self.assertIn(mm[0], full["files"])

    def test_the_gate_holds_an_unpinned_pack(self):
        cat = unfilled()                                  # (the real catalog with the default pack's pins nulled)
        with patch.object(GL, "catalog", lambda: copy.deepcopy(cat)):
            with self.assertRaises(SystemExit):            # (fail(): the refusal names what to fill)
                maya.glimmer_entry(GL.default_pack_name())

    def test_write_config_is_the_host_config_with_the_envelope(self):
        d = self.root / "models" / maya.GLIMMER
        files = {"model": d / "m.gguf", "drafter": d / "d.gguf"}   # (no mmproj: text only in this release)
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0}]}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_glimmer(gl_args(), pc, {"lib_dirs": []}, d, GL.default_pack_name(), files,
                                             262144, 2, self.root / "models", {})
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path.name, "saguaro-muse-glimmer-1.5-30b.json")
        self.assertEqual(cfg["engine"], "model-host")
        self.assertTrue(cfg["exe"].endswith("saguaro-model" + (".exe" if os.name == "nt" else "")))
        self.assertEqual(cfg["family"], "glimmer")
        self.assertEqual(cfg["model_name"], "Muse-Glimmer-1.5-30B")
        self.assertEqual(cfg["installer"]["family"], "glimmer")
        self.assertEqual(cfg["installer"]["quant"], GL.default_pack_name())   # (the menu's pack, kept on a setup again)
        self.assertEqual(cfg["tokenizer"], "gguf")
        self.assertEqual(cfg["max_context"], 262144)
        self.assertEqual(cfg["parallel"], 2)
        self.assertEqual(cfg["draft"], GL.DRAFT)                 # (the DFlash-2 drafter's width, 15)
        self.assertTrue(cfg["mtp_pack"].endswith("d.gguf"))
        self.assertTrue(cfg["pack"].endswith("m.gguf"))
        self.assertEqual(cfg["devices"], [0])
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        self.assertEqual(cfg["reasoning_effort"], "xhigh")
        self.assertEqual(cfg["installer"]["cards"], 1)

    def test_write_config_on_metal_omits_the_mmproj_without_a_reader(self):
        # (the real writer on a Mac, not the TestMacSetup mock: the default pack's mmproj is in the files,
        #  but vision_exe is None - host_config names neither the mmproj nor a reader, text only)
        d = self.root / "models" / maya.GLIMMER
        files = {"model": d / "m.gguf", "drafter": d / "d.gguf", "mmproj": d / "mmproj.gguf"}
        pc = {"backend": "metal", "gpus": [{"index": 0, "vram_gb": 27.2}]}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_glimmer(gl_args(), pc, {"lib_dirs": []}, d, GL.default_pack_name(), files,
                                             262144, 1, self.root / "models", {})
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["backend"], "metal")
        self.assertEqual(cfg["parallel"], 1)
        self.assertNotIn("mmproj", cfg)
        self.assertNotIn("vision_exe", cfg)
        self.assertTrue(cfg["mtp_pack"].endswith("d.gguf"))

    def test_setup_family_reads_a_written_config(self):
        cfg = {"engine": "model-host", "exe": "/x/saguaro-model", "family": "glimmer",
               "installer": {"family": "glimmer"}}
        self.assertEqual(maya.setup_family(cfg), "glimmer")
        self.assertEqual(Q.family_of(cfg), "glimmer")


if __name__ == "__main__":
    unittest.main()
