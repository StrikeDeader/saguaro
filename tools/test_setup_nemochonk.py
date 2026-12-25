"""tools/test_setup_nemochonk.py - NemoChonk's setup side, checked without the model and without a card.

    python -m unittest tools.test_setup_nemochonk

PLAN-nc-n1-7-setup.md (ref/PLAN-nemochonk.md row N1.7; ref/DECISIONS-ken-nemochonk.md Q2/Q10 revised/Q11/Q12
revised) and the 12-22 quant menu (PLAN-nc-gl-quant-menu.md): the catalog's entries (the published files, the
HF-API revision + sha256 pins, the importable-as-published sets, no Saguaro-made quant), the menu (Nano's first
screen + \"more published files\"; Flash not offered until a REPORT shows it ran on our engine; UD-IQ2_XXS held
(its two IQ4_XS tensors are dense and the card build's dense path does not read them yet - nc-gl-quant-types
merged 12-23, the GPU dense dispatcher wiring is the manager's open decision), UD-IQ3_XXS importable as published
since 12-23 (PLAN-int-14w.md: its Q3_K tensors are expert tensors the MoE path reads on the card); no mmproj
downloads - text only in this release, and the two Nano mmproj pins sit in held_types since 12-23, REVIEW-RESULT
F2: every mmproj stays held), the per-host offer (mangonel / mortar / Paul P40 / Mac with the plan's section-6 profiles; the
per-host defaults TODO markers until the G3 rows exist), the download notice and the licence install (section 2:
LICENSE.mistral5 next to the model, condition 2's MaaS / >$1B clause), the sha pinning (Q2/Q11: a published
file, pinned by revision and sha256, never re-quantized - the gate holds every file the tree has not pinned, and
a pinned pack downloads and entries build), the footprint (the GGUF header numbers of
ref/gguf-headers-nemochonk.md) and the price-table tie (data/api-prices.json prices both geometries).  The fit
figures are the published files' own; the engine's --plan --json (N1.1) is the fit authority once it ships.

CPU only; no download, no engine, no card.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from tools.nemochonk import setup as NC  # noqa: E402
import saguaro as maya  # noqa: E402  (the setup's wiring: the menu entry, the gated offer, the config)
import maya_quants as Q  # noqa: E402
import families  # noqa: E402

CATALOG_TEXT = (ROOT / "tools" / "nemochonk" / "models.json").read_text(encoding="utf-8")
HEADERS_REF = (ROOT / "ref" / "gguf-headers-nemochonk.md").read_text(encoding="utf-8")

# the HF API's revisions of 2026-12-20 (the tree entries the pins were read from)
REVS = {"ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF": "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b",
        "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": "230bd63684ec5070de38c6feecec8ce2767de429",
        "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF": "0ae3ff0111b4c61970dbc979d863cb626a465179",
        "Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF": "310933e5b01e8a97345eccd893ec0aa0516c45bd",
        "magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF": "10679fb44b8425ab3a9108fc17fd676f6a01fcd2"}


def unpinned(name: str, pack_name: str) -> dict:
    """The catalog with one pack's pins nulled (the synthetic unpinned catalog the gate's holding side and the
    entry's refusal are checked on)."""
    cat = NC.catalog()
    for e in cat["models"][name]["packs"][pack_name]["files"]:
        e.update({"name": None, "size": None, "sha256": None})
    return cat


def partly(name: str, pack_name: str) -> dict:
    """The catalog with only the pack's model file pinned (a stand-in digest) and the companions not: the
    synthetic half-pinned pack the gate's letting-through side is checked on."""
    cat = NC.catalog()
    first = True
    for e in cat["models"][name]["packs"][pack_name]["files"]:
        if e["role"] == "model" and first:
            e.update({"name": "m.gguf", "size": 53382640032, "sha256": "a" * 64})
            first = False
        else:
            e.update({"name": None, "size": None, "sha256": None})
    return cat


class PinnedCatalogCase(unittest.TestCase):
    """Runs with a synthetic catalog (NC.catalog patched); the real one is restored after."""

    def setUp(self):
        self._real = NC.catalog
        self.addCleanup(setattr, NC, "catalog", self._real)

    def use(self, cat: dict):
        NC.catalog = lambda: copy.deepcopy(cat)


class TestCatalogEntries(unittest.TestCase):
    def test_the_catalog_pins_the_family_and_the_trees_revisions(self):
        cat = NC.catalog()
        self.assertEqual(cat["family"], "nemochonk")
        self.assertEqual(cat["engine"], {"target": "saguaro-model", "exe": "saguaro-model",
                                         "planner": True})
        self.assertEqual(sorted(NC.models()), ["flash", "nano"])
        self.assertEqual(NC.models()["nano"]["name"], "NemoChonk-Nano-95B-A7B")
        self.assertEqual(NC.models()["flash"]["name"], "NemoChonk-Flash-422B-A24B")
        self.assertEqual(NC.models()["nano"]["context_max"], 1048576)
        self.assertEqual(NC.models()["flash"]["context_max"], 1048576)
        for repo, rev in REVS.items():
            self.assertIn(rev, CATALOG_TEXT, f"{repo}'s revision is not in the catalog")
        for name in ("nano", "flash"):
            for p in NC.packs(name).values():
                for e in p["files"]:
                    self.assertEqual(e["revision"], REVS[e["repo"]], f"{name}: {e['name']} pinned to the wrong tree")
                    self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")

    def test_the_packs_are_the_published_files(self):
        # (PLAN-nc-gl-quant-menu.md 12-22's menu: Nano = ggml-org MXFP4 + the small Q2_K file (the first screen)
        #  + unsloth UD-Q2_K_XL / UD-Q3_K_XL / UD-Q8_K_XL under "more published files"; every pack the model +
        #  the shared MTP head, no mmproj - the model host serves no pictures in this release.  Flash's packs
        #  stay on record, unoffered)
        self.assertEqual(sorted(NC.packs("nano")),
                         ["mxfp4", "q2_k", "ud_q2_k_xl", "ud_q3_k_xl", "ud_q8_k_xl"])
        self.assertEqual(sorted(NC.packs("flash")), ["mxfp4", "q2_k"])
        self.assertEqual(NC.first_screen("nano"), ["q2_k", "mxfp4"])
        self.assertEqual(NC.more_packs("nano"), ["ud_q2_k_xl", "ud_q3_k_xl", "ud_q8_k_xl"])
        nano = {p: [e["name"] for e in NC.pack_files("nano", p)] for p in NC.packs("nano")}
        self.assertEqual(nano["mxfp4"], ["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
                                         "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"])
        self.assertEqual(nano["q2_k"][0], "NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf")   # (the IQ2_M slot)
        self.assertEqual(nano["ud_q2_k_xl"][0], "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf")
        self.assertEqual(nano["ud_q3_k_xl"][0], "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf")
        self.assertEqual(nano["ud_q8_k_xl"][:2],
                         ["NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                          "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf"])
        for p in NC.packs("nano").values():                       # (every pack: the model file(s) + the mtp)
            self.assertEqual([e["role"] for e in p["files"] if e["role"] != "model"], ["mtp"])
        flash = NC.pack_files("flash", "mxfp4")
        self.assertEqual([e["role"] for e in flash], ["model", "model", "model", "mmproj", "mtp"])
        self.assertEqual([e["name"] for e in flash[:3]],
                         [f"NemoChonk-Flash-422B-A24B-Preview-MXFP4-0000{i}-of-00003.gguf" for i in (1, 2, 3)])
        # (the primary's exact pins - the HF API's of 2026-12-20, cross-checked against the fetched trees)
        model = NC.pack_files("nano", "mxfp4")[0]
        self.assertEqual(model["size"], 53382640032)
        self.assertEqual(model["sha256"], "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347")
        self.assertEqual(model["repo"], "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertTrue(NC.pinned(model))
        for p in list(NC.packs("nano").values()) + list(NC.packs("flash").values()):
            for e in p["files"]:
                self.assertTrue(NC.pinned(e), f"{e['name']} is not pinned")

    def test_the_menu_offers_nano_only_and_holds_the_iq_files(self):
        # (PLAN-nc-gl-quant-menu.md 12-22: Flash stays out until a REPORT shows it ran on our engine. UD-IQ3_XXS
        #  left the hold on 12-23 (PLAN-int-14w.md): nc-gl-quant-types merged, Q3_K is in moe_types.hpp's
        #  type_supported(), and its six Q3_K tensors are expert tensors - the MoE path reads them on the card -
        #  so it is importable as published. UD-IQ2_XXS stays held: its two IQ4_XS tensors are DENSE, and the
        #  card build's dense path (kernels/mm.cu's MmWeight / nc_ops_gpu.cu) takes F32 / BF16 / Q8_0 only; the
        #  GPU dense dispatcher's wiring is the manager's open decision (REPORT-nc-gl-quant-types.md section 5).
        #  The held file's pin stays on record in "held_types"; the two Nano mmproj pins left "others" into the
        #  hold on 12-23 (REVIEW-RESULT F2; PLAN-int-14w.md: every mmproj stays held - text only in this release),
        #  pins byte-identical, so held() and the not-importable check below cover them too)
        self.assertEqual(list(NC.offered_models()), ["nano"])
        self.assertIs(NC.models()["flash"]["offered"], False)
        held = NC.held("nano")
        self.assertEqual(held["repo"], "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertRegex(held["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(sorted(held["files"]),
                         ["NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"])
        for path, pin in held["files"].items():
            self.assertIsInstance(pin, list)
            self.assertIsInstance(pin[0], int)
            self.assertRegex(pin[1], r"^[0-9a-f]{64}$")
        imp = {(e["repo"], e["name"]) for e in NC.importable("nano")}
        for path in held["files"]:
            self.assertNotIn((held["repo"], path), imp, f"{path} is held, not importable")
        # (UD-IQ3_XXS returned on 12-23: importable as published, its pin unchanged from the hold's record)
        returned = [e for e in NC.importable("nano")
                    if e["name"] == "NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf"]
        self.assertEqual(len(returned), 1)
        self.assertEqual(returned[0]["repo"], "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertEqual(returned[0]["size"], 41400149536)
        self.assertEqual(returned[0]["sha256"],
                         "188ff74867fc4e4658269c961164232537bb8a7bc1666b6d91a780c1a5861e29")
        # (the menu's sizes: the main file's, the MTP head beside it)
        self.assertAlmostEqual(NC.main_gb("nano", "mxfp4"), 53.38, places=2)
        self.assertAlmostEqual(NC.drafter_gb("nano", "mxfp4"), 3.53, places=2)
        self.assertAlmostEqual(NC.main_gb("nano", "ud_q8_k_xl"), 58.02, places=2)
        self.assertAlmostEqual(NC.main_gb("nano", "ud_q2_k_xl"), 38.33, places=2)
        self.assertAlmostEqual(NC.main_gb("nano", "ud_q3_k_xl"), 49.91, places=2)

    def test_no_saguaro_made_quant_q2_q11(self):
        # (Q2/Q11: importable as published, never re-quantized - the catalog carries no quant recipe of its
        #  own.  \"packs\" is the catalog's downloadable-group structure, not a recipe, so it is not forbidden)
        forbidden = {"bpw", "quantize", "requant", "made", "recipe", "local"}
        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    self.assertNotIn(k, forbidden, f"the catalog carries a Saguaro-made-quant key {k!r}")
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)
        walk(NC.catalog())
        # (every \"others\" repo is an external one - by its repo + revision - and its files are the
        #  [size, sha256] pins: Saguaro made none of them, re-quantized none)
        for name in ("nano", "flash"):
            for key, o in NC.others(name).items():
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
                    self.assertNotIn("imatrix", path, f"{key}/{path}: a quantization input is not a model file")

    def test_the_importable_files_are_the_published_ones_q2_q11(self):
        # (Q2/Q11: importable as published - --import-model matches a local copy by size and sha256 against
        #  every published GGUF: the packs' files and the \"others\" files, each pinned.  UD-IQ3_XXS joined
        #  \"others\" on 12-23 (PLAN-int-14w.md); UD-IQ2_XXS stays held and is not importable)
        for name in ("nano", "flash"):
            n_packs = sum(len(p["files"]) for p in NC.packs(name).values())
            n_others = sum(len(o.get("files") or {}) for o in NC.others(name).values())
            imp = NC.importable(name)
            self.assertEqual(len(imp), n_packs + n_others, name)
            for e in imp:
                self.assertEqual(set(e), {"name", "size", "sha256", "repo", "revision"})
                self.assertIsInstance(e["size"], int)
                self.assertGreater(e["size"], 0)
                self.assertRegex(e["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")
        named = {(e["repo"], e["name"]) for e in NC.importable("nano")}
        self.assertIn(("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                       "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"), named)
        self.assertIn(("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                       "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"), named)
        self.assertIn(("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                       "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf"), named)

    def test_the_license_file_and_the_notice_section_2(self):
        self.assertEqual(NC.license_files(), ["LICENSE.mistral5"])
        self.assertEqual(NC.catalog()["license_files"], ["LICENSE.mistral5"])
        lines = NC.notice().split("\n")
        self.assertEqual(len(lines), 2, "the notice is two lines (section 2)")
        self.assertIn("Mistral 5 Ecosystem Open-Weight License", lines[0])
        self.assertIn("LICENSE.mistral5", lines[0])
        self.assertIn("commercial licence", lines[1])            # (condition 2's MaaS / >$1B clause)
        self.assertIn("$1B", lines[1])
        self.assertIn("Model-as-a-Service", lines[1])

    def test_the_state_figures_are_the_plans(self):
        # (ref/PLAN-nemochonk.md section 3: int8 K/V 4,752 B/token + indexer keys 1,188 B/token, the GDP
        #  state 31.7 MB; the plan does not compute Flash's - TODO, not invented)
        st = NC.models()["nano"]["state"]
        self.assertEqual(st["kv_bytes_per_token"], 4752)
        self.assertEqual(st["index_keys_bytes_per_token"], 1188)
        self.assertEqual(st["gdp_state_mb"], 31.7)
        fst = NC.models()["flash"]["state"]
        self.assertIsNone(fst["kv_bytes_per_token"])
        self.assertIsNone(fst["index_keys_bytes_per_token"])
        self.assertIsNone(fst["gdp_state_mb"])

    def test_the_footprint_figures_are_the_headers(self):
        # (ref/gguf-headers-nemochonk.md: the GGUF headers' own bytes - the primary's experts 47,915,728,896
        #  of 53,363,369,260; the Q2_K file's 38,755,368,960 of 44,203,009,324; UD-Q8_K_XL's 58,005,482,044 of
        #  which the experts 47,915,728,896; Flash's MXFP4 215,620,780,032 of 233,325,390,548 - the plan's
        #  \"215.6 GB\" and \"17 GB at Q8_0\" to the byte.  The menu's UD-Q2_K_XL / UD-Q3_K_XL carry no header
        #  figures in the worktree: None, never invented)
        fp = NC.footprint("nano")
        self.assertEqual(fp["mxfp4"]["weights_bytes"], 53363369260)
        self.assertEqual(fp["mxfp4"]["experts_bytes"], 47915728896)
        self.assertEqual(fp["q2_k"]["weights_bytes"], 44203009324)
        self.assertEqual(fp["q2_k"]["experts_bytes"], 38755368960)
        self.assertEqual(fp["ud_q8_k_xl"]["weights_bytes"], 58005482044)
        self.assertEqual(fp["ud_q8_k_xl"]["experts_bytes"], 47915728896)
        self.assertIsNone(fp["ud_q2_k_xl"]["weights_bytes"])
        self.assertIsNone(fp["ud_q3_k_xl"]["experts_bytes"])
        ffp = NC.footprint("flash")
        self.assertEqual(ffp["mxfp4"]["weights_bytes"], 233325390548)
        self.assertEqual(ffp["mxfp4"]["experts_bytes"], 215620780032)
        self.assertEqual(ffp["q2_k"]["weights_bytes"], 192103770836)
        for fig in ("53,363,369,260", "47,915,728,896", "58,005,482,044", "215,620,780,032", "233,325,390,548"):
            self.assertIn(fig, HEADERS_REF, f"{fig} is not on record in ref/gguf-headers-nemochonk.md")


class TestPerHostOffer(unittest.TestCase):
    def test_the_four_hosts(self):
        for name in ("nano", "flash"):
            self.assertEqual(sorted(NC.hosts(name)), ["mac", "mangonel", "mortar", "paul"])

    def test_the_host_profiles_are_the_plans(self):
        # (families/qwen4.py's HARDWARE + ref/PLAN-nemochonk.md section 6: mangonel 4x T4, mortar the 9070 XT,
        #  Paul the P40, the Mac the M2 Max 32 GB)
        for name in ("nano", "flash"):
            h = NC.hosts(name)
            self.assertEqual(h["mangonel"]["cards"], [15.0] * 4)
            self.assertEqual((h["mangonel"]["ram_gb"], h["mangonel"]["backend"], h["mangonel"]["arch"]),
                             (251, "cuda", "sm_75"))
            self.assertEqual((h["mortar"]["cards"], h["mortar"]["ram_gb"], h["mortar"]["backend"],
                             h["mortar"]["arch"]), ([16.0], 96, "hip", "gfx1201"))
            self.assertEqual((h["paul"]["cards"], h["paul"]["ram_gb"], h["paul"]["backend"], h["paul"]["arch"]),
                             ([24.0], 32, "cuda", "sm_61"))
            self.assertEqual((h["mac"]["cards"], h["mac"]["ram_gb"], h["mac"]["backend"], h["mac"]["arch"]),
                             ([24.0], 32, "metal", "apple"))

    def test_the_per_host_defaults_are_todo_markers(self):
        # (PLAN-nc-n1-7-setup.md: \"Per-host defaults stay TODO markers until the G3 rows exist (the manager
        #  fills them)\" - no host's default is set yet, on either geometry; Paul's nano host carries Q12
        #  revised's ud_iq2_xxs naming as \"named\", which is a decision on record, not the default's fill -
        #  the 12-22 menu holds that file (still held on 12-23: its IQ4_XS tensors are dense and the card
        #  build's dense path does not read them yet), and the record says so)
        for name in ("nano", "flash"):
            for host in NC.hosts(name):
                d = NC.default_for(host, name)
                self.assertIsNone(d.get("pack"), f"{name}/{host}: a default is set before G3")
                self.assertIn("TODO (G3)", d["_"])
                self.assertFalse(NC.is_default_filled(host, name))
        named = NC.hosts("nano")["paul"].get("named")
        self.assertIn("ud_iq2_xxs (Q12 revised, 2026-12-19", named)
        self.assertIn("held 12-22", named)

    def test_an_unknown_host_is_refused(self):
        with self.assertRaises(KeyError):
            NC.fit("nowhere", "nano")
        with self.assertRaises(KeyError):
            NC.default_for("nowhere", "nano")
        with self.assertRaises(KeyError):
            NC.model("nowhere")
        with self.assertRaises(KeyError):
            NC.pack("nano", "nowhere")


class TestShaPinning(PinnedCatalogCase):
    def test_the_gate_holds_a_pack_that_is_not_pinned(self):
        # (synthetic: the tree has not pinned the pack - the gate holds every file of it; the license entry is
        #  exempt by role and always comes through)
        self.use(unpinned("nano", "mxfp4"))
        got = NC.downloadable("nano", "mxfp4")
        self.assertEqual(got, [])
        self.assertEqual(NC.download_gb("nano", "mxfp4"), 0.0)
        self.assertEqual(NC.unpinned(NC.pack_files("nano", "mxfp4")), ["model", "mtp"])

    def test_entry_refuses_while_the_pack_is_unpinned(self):
        self.use(unpinned("nano", "mxfp4"))
        with self.assertRaises(ValueError) as cm:
            NC.entry("nano", "mxfp4")
        self.assertIn("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", str(cm.exception))

    def test_pinned_needs_the_name_the_size_and_the_sha(self):
        good = {"role": "model", "name": "m.gguf", "size": 53382640032, "sha256": "a" * 64}
        self.assertTrue(NC.pinned(good))
        self.assertFalse(NC.pinned({**good, "name": None}))
        self.assertFalse(NC.pinned({**good, "size": None}))
        self.assertFalse(NC.pinned({**good, "size": 0}))
        self.assertFalse(NC.pinned({**good, "sha256": None}))
        self.assertFalse(NC.pinned({**good, "sha256": "A" * 64}))       # (uppercase: not the digest's form)
        self.assertFalse(NC.pinned({**good, "sha256": "a" * 63}))
        self.assertFalse(NC.pinned({**good, "sha256": "z" * 64}))
        # (the license file is exempt: it comes from the repo, the house's LICENSE handling)
        self.assertTrue(NC.pinned({"role": "license", "name": "LICENSE.mistral5", "size": None, "sha256": None}))

    def test_a_pinned_file_downloads_and_an_unpinned_one_is_held(self):
        # (synthetic: the model pinned with a stand-in digest, the companions not - the gate lets the model
        #  through, holds the rest)
        self.use(partly("nano", "mxfp4"))
        got = [(e["role"], e["name"]) for e in NC.downloadable("nano", "mxfp4")]
        self.assertEqual(got, [("model", "m.gguf")])
        self.assertAlmostEqual(NC.download_gb("nano", "mxfp4"), 53.38, places=2)
        self.assertEqual(NC.unpinned(NC.pack_files("nano", "mxfp4")), ["mtp"])

    def test_the_real_packs_are_pinned_and_the_entries_build(self):
        # (the real catalog: every pack is pinned - the HF API's pins of 2026-12-20 - so it downloads, and the
        #  entry the setup's offer_download reads builds from it; the menu's unsloth packs carry their model from
        #  unsloth's tree and the shared MTP head from the primary's, the source recorded per file)
        m = NC.entry("nano", "mxfp4")
        self.assertEqual(m["repo"], "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF")
        self.assertEqual(m["revision"], REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"])
        self.assertEqual(set(m["files"]), {"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
                                           "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"})
        self.assertEqual(m["sha256"]["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
                          "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347")
        self.assertEqual(m["sources"]["NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
                          ("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                           REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
        self.assertAlmostEqual(m["download_gb"], 56.91, places=2)
        self.assertEqual(m["license_files"], ["LICENSE.mistral5"])
        self.assertEqual(m["notice"], NC.notice())
        # (the menu's unsloth packs: the model from unsloth's tree, the MTP head from the primary's)
        for pack, first in (("ud_q2_k_xl", "NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf"),
                            ("ud_q3_k_xl", "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf"),
                            ("ud_q8_k_xl", "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf")):
            p = NC.entry("nano", pack)
            self.assertEqual(p["sources"][first],
                             ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                              REVS["unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
            self.assertEqual(p["sources"]["mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"],
                             ("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                              REVS["ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"]))
        self.assertAlmostEqual(NC.entry("nano", "ud_q8_k_xl")["download_gb"], 61.56, places=2)
        # (Flash's primary: three model shards + the companions - on record, unoffered)
        fm = NC.entry("flash", "mxfp4")
        self.assertEqual(len([n for n in fm["files"] if n.endswith(".gguf") and "0000" in n]), 3)
        self.assertAlmostEqual(fm["download_gb"], 244.64, places=2)

    def test_the_url_is_the_pinned_revision(self):
        e = NC.pack_files("nano", "mxfp4")[0]
        self.assertEqual(NC.url(e), "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                                    f"/resolve/{REVS['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF']}"
                                    "/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        s = NC.pack_files("nano", "ud_q8_k_xl")[0]          # (the folder'd shard)
        self.assertEqual(NC.url(s), "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                                    f"/resolve/{REVS['unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF']}"
                                    "/UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf")

    def test_the_entry_url_carries_the_folder(self):
        # (the download URL offer_download builds: the entry through saguaro.py file_url - the UD-Q8_K_XL pack's
        #  shards live under a subfolder, so the entry's source_folders must carry it or the URL 404s; the pack's
        #  MTP head from the primary repo and the flat packs' files stay at the top.  (The menu's foldered pack -
        #  PLAN-nc-gl-quant-menu.md; the UD-Q4_K_XL this test was written on left the packs for "others".))
        m = NC.entry("nano", "ud_q8_k_xl")
        unsloth = f"https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF" \
                  f"/resolve/{REVS['unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF']}"
        for n in ("NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
                  "NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00002-of-00002.gguf"):
            self.assertEqual(maya.file_url(m, n), f"{unsloth}/UD-Q8_K_XL/{n}")
        mtp = "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
        self.assertEqual(maya.file_url(m, mtp),
                         "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                         f"/resolve/{REVS['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF']}/{mtp}")
        flat = NC.entry("nano", "mxfp4")
        model = "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
        self.assertEqual(maya.file_url(flat, model),
                         "https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF"
                         f"/resolve/{REVS['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF']}/{model}")


class TestNoticeAndLicenses(unittest.TestCase):
    def test_the_license_installs_next_to_the_model_section_2(self):
        with tempfile.TemporaryDirectory() as t:
            model = Path(t) / "models" / "NemoChonk-Nano-95B-A7B"
            self.assertEqual(NC.install_licenses(model), ["LICENSE.mistral5"])
            self.assertEqual([p.name for p in model.iterdir()], ["LICENSE.mistral5"])
            text = (model / "LICENSE.mistral5").read_text(encoding="utf-8")
            self.assertIn("Mistral 5 Ecosystem Open-Weight License", text)
            self.assertIn("2026 - Mistral", text)
            self.assertIn("Model as a Service", text)
            # (again: the same file, no second copy's worth of trouble)
            self.assertEqual(NC.install_licenses(model), ["LICENSE.mistral5"])
            # (the repo's copy is the published text, byte for byte)
            self.assertEqual((model / "LICENSE.mistral5").read_bytes(),
                             (ROOT / "LICENSE.mistral5").read_bytes())

    def test_the_notice_is_what_the_download_shows(self):
        self.assertEqual(NC.notice(), "\n".join(NC.catalog()["notice"]))
        self.assertIn("Mistral", NC.notice())


class TestFit(unittest.TestCase):
    def test_the_per_host_fit_is_the_plans(self):
        # (ref/PLAN-nemochonk.md section 6's hosts + the packs' header footprints; the engine's --plan --json
        #  (N1.1) is the fit authority once it ships)
        for name in ("nano", "flash"):
            for host in NC.hosts(name):
                f = NC.fit(host, name)
                self.assertTrue(f["planner"], f"{name}/{host}: the fit is the engine's --plan once it ships")
                self.assertIn("said", f)
                self.assertEqual(f["context_max"], 1048576)
                self.assertEqual(f["packs"], NC.footprint(name))
                self.assertIsNone(f["default"].get("pack"))
        f = NC.fit("paul", "nano")
        self.assertEqual(f["arch"], "sm_61")
        self.assertEqual(f["packs"]["ud_q8_k_xl"]["weights_gib"], round(58005482044 / 2**30, 2))
        self.assertEqual(NC.fit("mortar", "nano")["state"]["kv_bytes_per_token"], 4752)

    def test_the_engine_is_named_and_is_the_planner(self):
        # (the model host serves the family - saguaro-model links the family's Model, models/nemochonk; there is
        #  no saguaro-nemochonk target of its own)
        self.assertEqual(NC.engine(), {"target": "saguaro-model", "exe": "saguaro-model", "planner": True})
        self.assertEqual(NC.FAMILY, "nemochonk")
        self.assertEqual(NC.LICENSE_FILE, "LICENSE.mistral5")


class TestAbout(unittest.TestCase):
    def test_the_model_row_names_the_model_its_engine_and_the_licence(self):
        for name, frag in (("nano", "NemoChonk Nano"), ("flash", "NemoChonk Flash")):
            a = NC.about(name)
            self.assertIn(frag, a)
            self.assertIn("saguaro-model", a)   # (the model host serves the family)
            self.assertIn("Mistral 5 Ecosystem Open-Weight License", a)
            self.assertIn("LICENSE.mistral5", a)
            self.assertNotIn("tok/s", a)              # (no speed claim: G3 has not measured - Ken Q1)
            self.assertNotIn("Pixtral", a)            # (no pictures promised: the model host serves none
            self.assertNotIn("video", a)              #  in this release - text only, PLAN-nc-gl-quant-menu)

    def test_the_menu_row_says_what_is_offered_and_what_is_not(self):
        # (PLAN-nc-gl-quant-menu.md 12-22: Nano's row names the menu's packs; Flash's says it is not offered)
        nano = NC.about("nano")
        for frag in ("Q2_K", "MXFP4", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q8_K_XL", "more published files",
                     "text only in this release"):
            self.assertIn(frag, nano, f"nano's row does not say {frag!r}")
        flash = NC.about("flash")
        self.assertIn("not offered in this release", flash)


class TestPriceTable(unittest.TestCase):
    def test_the_price_table_prices_both_geometries(self):
        # (NEW-MODEL-CHECKLIST section 6: \"the API price table has its entry\"; PLAN-nc-n1-7-setup.md's
        #  \"price-table entry\".  The figures are OpenRouter's list of 2026-12-20 - mistral-5-nano at
        #  0.042/0.005/0.12 and mistral-5-flash at 0.084/0.01/0.24 per 1M - read exactly (per-token x 1e6);
        #  serve/test_savings.py carries the resolution side, this ties the catalog's names to the entries)
        doc = json.loads((ROOT / "data" / "api-prices.json").read_text(encoding="utf-8"))
        for mkey, entry, ids, want in (("nano", "nemochonk-nano", "mistralai/mistral-5-nano", (0.042, 0.005, 0.12)),
                                       ("flash", "nemochonk-flash", "mistralai/mistral-5-flash",
                                        (0.084, 0.01, 0.24))):
            e = doc["prices"][entry]
            self.assertEqual(e["api"], "Mistral")
            self.assertEqual(e["openrouter"], ids)
            self.assertEqual((e["input"], e["cached"], e["output"]), want)
            self.assertGreater(e["output"], e["input"])
            name = NC.models()[mkey]["name"]
            fits = [n for n, p in doc["prices"].items() if re.search(p["match"], name, re.I)]
            self.assertEqual(fits, [entry], f"{name} resolves to {fits}")


def nc_args(**kw):
    """The setup's `a` for the wiring tests: the fields model_option and write_config_nemochonk read."""
    base = dict(model=None, nc_geometry=None, mm3_quant=None, model_dir=None, models_dir=None,
                backend="cuda", yes=True, port=None, host=None, api_key=None, env=[], parallel=None,
                context=None, download_model=False, no_vision=False, gpus=None, gpu=None, llama_dir=None)
    base.update(kw)
    return SimpleNamespace(**base)


class TestSetupWiring(unittest.TestCase):
    """saguaro.py's side of NemoChonk (setup-nc-gl-offer part 3): the model question's entry, the catalog's gate
    through nemochonk_entry, the config write_config_nemochonk writes (NC.host_config() with the setup's envelope
    around it), and setup_family's reading of a written config.  CPU only: no engine, no card, no download."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def test_the_model_question_carries_the_family(self):
        self.assertIn("nemochonk", maya.FAMILIES)
        self.assertEqual(maya.FAMILY_SHOWN["nemochonk"], "NemoChonk")
        self.assertEqual(maya.NEMOCHONK, "NemoChonk")
        im = families.ids_map()
        self.assertEqual(im["NemoChonk"], "nemochonk")
        self.assertEqual(im["NemoChonk-Nano-95B-A7B"], "nemochonk")
        self.assertEqual(im["NemoChonk-Flash-422B-A24B"], "nemochonk")

    def test_model_option_sets_the_model_and_the_geometry(self):
        a = nc_args(model="nemochonk")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.NEMOCHONK)
        self.assertIsNone(a.nc_geometry)                 # (the family: the geometry is asked at the setup)
        a = nc_args(model="nemochonk-nano")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.model, maya.NEMOCHONK)
        self.assertEqual(a.nc_geometry, "nano")
        a = nc_args(model="nemochonk-flash")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.nc_geometry, "flash")

    def test_the_entry_is_the_packs_files(self):
        m = maya.nemochonk_entry("nano", "mxfp4")
        self.assertEqual(sorted(m["files"]), sorted(e["name"] for e in NC.pack_files("nano", "mxfp4")))
        self.assertAlmostEqual(m["download_gb"], NC.download_gb("nano", "mxfp4"), places=3)
        self.assertEqual(m["format"], "nemochonk-gguf")

    def test_the_gate_holds_an_unpinned_pack(self):
        cat = unpinned("nano", "mxfp4")                  # (the real catalog with the pack's pins nulled)
        with patch.object(NC, "catalog", lambda: copy.deepcopy(cat)):
            with self.assertRaises(SystemExit):          # (fail(): the refusal names what to fill)
                maya.nemochonk_entry("nano", "mxfp4")

    def test_write_config_is_the_host_config_with_the_envelope(self):
        d = self.root / "models" / "NemoChonk-Nano-95B-A7B"
        files = {"model": d / "m.gguf", "model_files": [d / "m.gguf"],
                 "mmproj": d / "mm.gguf", "mtp": d / "mtp.gguf"}
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16.0}]}
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "write_run_script", lambda p, port: p.with_name("run-" + p.stem + ".sh")):
            path = maya.write_config_nemochonk(nc_args(), pc, {"lib_dirs": []}, d, "nano", "mxfp4", files,
                                               262144, 2, self.root / "models", {})
        cfg = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(path.name, "saguaro-nemochonk-nano.json")
        self.assertEqual(cfg["engine"], "model-host")
        self.assertTrue(cfg["exe"].endswith("saguaro-model" + (".exe" if os.name == "nt" else "")))
        self.assertEqual(cfg["family"], "nemochonk")             # (the host's registered name)
        self.assertEqual(cfg["model_name"], "NemoChonk-Nano-95B-A7B")
        self.assertEqual(cfg["installer"]["family"], "mistral5")  # (the server's family name for it)
        self.assertEqual(cfg["installer"]["nemochonk_geometry"], "nano")
        self.assertEqual(cfg["installer"]["quant"], "mxfp4")
        self.assertEqual(cfg["tokenizer"], "gguf")
        self.assertEqual(cfg["max_context"], 262144)
        self.assertEqual(cfg["parallel"], 2)
        self.assertEqual(cfg["draft"], NC.DRAFT)                 # (the MTP head's width, 3)
        self.assertTrue(cfg["mtp_pack"].endswith("mtp.gguf"))
        self.assertTrue(cfg["pack"].endswith("m.gguf"))
        self.assertEqual(cfg["devices"], [0])
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertEqual(cfg["installer"]["cards"], 1)

    def test_setup_family_reads_a_written_config(self):
        cfg = {"engine": "model-host", "exe": "/x/saguaro-model", "family": "nemochonk",
               "installer": {"family": "mistral5", "nemochonk_geometry": "nano"}}
        self.assertEqual(maya.setup_family(cfg), "nemochonk")
        self.assertEqual(Q.family_of(cfg), "mistral5")           # (the server reads it as mistral5)


if __name__ == "__main__":
    unittest.main()
