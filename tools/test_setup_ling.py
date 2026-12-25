"""tools/test_setup_ling.py - Ling-3.2-air in the setup (saguaro.py set_up_ling and its steps): its names and ids,
its own defaults (inclusionAI's generation_config.json), the download table (a size is offered once its files are
listed and pinned), the model step (sha256-checked), the tokenizer with the model's own chat template, the config
(one a size, the user's choices kept), the picker's row and the fit words.  Re-taken from upstream's
(tools/test_setup_ling.py, intake 0962546bb) with the wiring (U84b step 2), adapted to this tree: saguaro.py's
folder names (default_models_dir, Saguaro-data), its AMD memory rule (ik2_amd_room / gpu_reserve_mib - no
hy4_apu_gib / hip_reserve_mib here), configs under the saguaro- name, no --force-fit option, and no
serve/model_pull.py catalog rows for Ling yet (that file diverged; the page's download list is follow-up work).
"""
from __future__ import annotations

import contextlib
import io
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
from families import ling as LINGF  # noqa: E402
import maya_quants as Q  # noqa: E402

S_NAME = "Ling-3.2-air-Maya-S-IQ2_XXS.gguf"
S_BYTES = 36912008640
S_SHA = "9fed99fc3beff053b96f8ef1cc40bb1b1cf926e201a121803d38f7927f60dd74"
M_NAME = "Ling-3.2-air-Maya-M-IQ2_S.gguf"
M_BYTES = 45971705280
M_SHA = "1b43c9956d6ac3706744b0f043113a9b4d9269d51f77a56fb506d1332c9f4a88"
L_FILES = {"Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf": [49602151040, "aeed7796e48c713c6b1d5efd8c0db8c231fb8a0908542be881da6f0cea330def"],
           "Ling-3.2-air-Maya-L-IQ3_S-00002-of-00002.gguf": [9581612064, "799e308aa227dc1faaa52a414d67c87b0d9adccd387c1c265b8eeb2b7a4842c8"]}
V_NAME = "Ling-3.2-air-mmproj-BF16.gguf"
V_BYTES = 869332480
V_SHA = "4a6c6063070714617b62093baba9dfb040e4bee1f9019be6c81b6a16880117bb"


def args(**kw):
    base = dict(model=maya.LING, ling_quant=None, hy4_quant=None, mm3_quant=None, ds4_quant=None, qfn_quant=None,
                ik2_quant=None, model_dir=None, models_dir=None, gguf_dir=None, draft=None, backend="cuda",
                yes=True, check=False, port=None, host=None, api_key=None, env=[], no_vision=False, context=None,
                gpus=None, gpu=None, nvcc=None, repack=False, parallel=None, drafting=None, kv=None)
    base.update(kw)
    return SimpleNamespace(**base)


def manifest(revision="", l_files=None):
    """The table as it is, with another commit (a published one) or files for a size not uploaded yet."""
    man = json.loads(maya.LING_MANIFEST.read_text(encoding="utf-8"))
    man["revision"] = revision
    if l_files is not None:
        man["quants"]["Ling-3.2-air-Maya-L"]["files"] = l_files
    return man


def with_manifest(man):
    """saguaro.py and tools/ling_fit.py both read the table: the same one for both."""
    return (mock.patch.object(LINGF, "download_manifest", lambda: man),
            mock.patch.object(maya, "read_json", lambda p, *a, **k: man if Path(p) == maya.LING_MANIFEST
                              else REAL_READ(p, *a, **k)))


REAL_READ = maya.read_json


class Names(unittest.TestCase):
    def test_choose_family(self):
        self.assertEqual(maya.choose_family(args(), {}), "ling")
        self.assertEqual(maya.family_target("ling"), maya.LING_TARGET)
        self.assertEqual(maya.exe_for_target(maya.LING_TARGET).name, maya.LING_EXE.name)

    def test_ids_and_names(self):
        self.assertEqual(Q.resolve("ling"), ("ling", None))
        self.assertEqual(Q.resolve("Ling-3.2-air"), ("ling", None))
        for name in ("ling-3.2-air-maya-s", "Ling-3.2-air-Maya-S", "LING-3.2-AIR-MAYA-S"):
            self.assertEqual(Q.resolve(name), ("ling", "maya-s"), name)
        self.assertIsNone(Q.resolve("ling-maya-s"))
        self.assertIsNone(Q.resolve("ling-3.2-air-maya-xs"))   # (no such size)
        self.assertEqual(Q.shown("ling", "maya-s", 36.91), "Ling-3.2-air · Maya-S (37 GB)")
        self.assertEqual(Q.shown("ling"), "Ling-3.2-air")
        self.assertEqual(Q.full_name("ling", "maya-s"), "Ling-3.2-air-Maya-S")
        self.assertEqual(Q.config_stem("ling", None), "maya-ling-3.2-air")
        self.assertEqual(Q.config_stem("ling", "maya-s"), "maya-ling-3.2-air-maya-s")
        self.assertEqual(maya.LING_QUANTS, {"maya-s": "Ling-3.2-air-Maya-S", "maya-m": "Ling-3.2-air-Maya-M",
                                            "maya-l": "Ling-3.2-air-Maya-L"})

    def test_label_and_key(self):
        cfg = {"exe": "/b/saguaro-ling", "installer": {"family": "ling", "ling_quant": "maya-s",
                                                       "quant": "Ling-3.2-air-Maya-S"}}
        self.assertEqual(Q.config_label(cfg), "Ling-3.2-air · Maya-S")
        self.assertEqual(Q.config_key(cfg), "maya-s")
        own = {"exe": "/b/saguaro-ling", "installer": {"family": "ling", "quant": "local"}}
        self.assertEqual((Q.config_label(own), Q.config_key(own)), ("Ling-3.2-air", None))

    def test_its_own_defaults(self):
        """inclusionAI/Ling-3.2-air's generation_config.json: do_sample, temperature 1.0, top_k 20, top_p 0.95 - no
        min-p, no penalties; thinking on (its template's default).  Every size and a GGUF of the user's own the same."""
        want = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high")
        for inst in ({"family": "ling", "ling_quant": "maya-s"}, {"family": "ling", "ling_quant": "maya-l"},
                     {"family": "ling", "quant": "local"}):
            self.assertEqual(Q.model_defaults({"exe": "/b/saguaro-ling", "installer": inst}), want)
        self.assertEqual(Q.model_defaults({"exe": "build/saguaro-ling", "args": ["--gguf", "x.gguf"]}), want)
        man = LINGF.download_manifest()
        self.assertEqual((man["sampling"], man["reasoning_effort"]), want)

    def test_model_option(self):
        a = args(model="ling-3.2-air-maya-s")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.ling_quant), (maya.LING, "maya-s"))
        a = args(model="ling-3.2-air-maya-m")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.ling_quant), (maya.LING, "maya-m"))
        a = args(model="ling-3.2-air")                      # (the model by its name: its files asked)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.ling_quant), (maya.LING, None))
        for i in ("ling-3.2-air-maya-s", "ling-3.2-air-maya-m", "ling-3.2-air-maya-l"):
            self.assertIn(i, maya.named_quants())
        # (the other models' ids: all of them, in their order - and no other model's name turns into Ling)
        self.assertEqual([i for i in maya.named_quants() if not i.startswith("ling-")],
                         [i for f, _, _, i in Q.QUANTS if f != "ling"])
        a = args(model="minimax-maya-s")
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.mm3_quant), (maya.MM3, "gguf-s"))


class Table(unittest.TestCase):
    def test_the_table(self):
        m = LINGF.download_manifest()
        self.assertEqual((m["name"], m["license"], m["repo"]),
                         ("Ling-3.2-air", "MIT", "peasantsmith/Ling-3.2-air-Maya-GGUF"))
        self.assertEqual(list(m["quants"]), ["Ling-3.2-air-Maya-S", "Ling-3.2-air-Maya-M", "Ling-3.2-air-Maya-L"])
        self.assertEqual(m["quants"]["Ling-3.2-air-Maya-S"]["files"], {S_NAME: [S_BYTES, S_SHA]})
        self.assertEqual(m["quants"]["Ling-3.2-air-Maya-M"], {"about": "IQ2_S", "files": {M_NAME: [M_BYTES, M_SHA]}})
        self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")   # (the Hub repo's commit that has S, M and vision/)
        self.assertEqual(m["quants"]["Ling-3.2-air-Maya-L"], {"about": "IQ3_S", "files": L_FILES})
        self.assertEqual(m["vision"]["revision"], m["revision"])
        for q, spec in m["quants"].items():            # (a file's name carries the model, the size and its quant type)
            for name, (size, sha) in spec["files"].items():
                self.assertRegex(name, r"^" + q + r"-[A-Z0-9_]+(-\d{5}-of-\d{5})?\.gguf$")
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
                self.assertGreater(size, 1 << 30)
        self.assertEqual(LINGF.listed(), ["Ling-3.2-air-Maya-S", "Ling-3.2-air-Maya-M", "Ling-3.2-air-Maya-L"])

    def test_vision_pinned(self):
        """The pictures: the mmproj from the repo (vision/ at the table's commit), by size and sha256."""
        m = maya.ling_vision_model()
        rev = LINGF.download_manifest()["revision"]
        self.assertEqual((m["repo"], m["revision"], m["folder"]), ("peasantsmith/Ling-3.2-air-Maya-GGUF", rev, "vision"))
        self.assertEqual((m["files"], m["sha256"], m["format"]), ({V_NAME: V_BYTES}, {V_NAME: V_SHA}, "mmproj"))
        self.assertEqual(maya.file_url(m, V_NAME),
                         f"https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF/resolve/{rev}/vision/{V_NAME}")

    def test_offered_only_once_pinned(self):
        """A size is downloadable once the table names the commit that has its files; until then it is set up from a
        folder that has them, and has no size to offer on screen."""
        self.assertTrue(maya.ling_listed("maya-s"))
        self.assertTrue(maya.ling_listed("maya-m") and maya.ling_listed("maya-l"))
        for k in ("maya-xs", None):
            self.assertFalse(maya.ling_listed(k))
            self.assertFalse(maya.ling_published(k))
        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2:
            self.assertTrue(maya.ling_published("maya-s"))
            self.assertTrue(maya.ling_published("maya-m"))
            self.assertTrue(maya.ling_published("maya-l"))
            e = maya.ling_entry("maya-l")   # (two files: the first shard is the one the engine opens)
            self.assertEqual((list(e["files"]), e["gguf"]), (["Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf", "Ling-3.2-air-Maya-L-IQ3_S-00002-of-00002.gguf"], "Ling-3.2-air-Maya-L-IQ3_S-00001-of-00002.gguf"))
            e = maya.ling_entry("maya-s")
            self.assertEqual((e["repo"], e["revision"], e["files"], e["sha256"], e["gguf"]),
                             ("peasantsmith/Ling-3.2-air-Maya-GGUF", "0" * 40, {S_NAME: S_BYTES}, {S_NAME: S_SHA}, S_NAME))
            self.assertAlmostEqual(e["download_gb"], 36.91, places=2)
            self.assertEqual(maya.hf_url(e["repo"], e["revision"], e["folder"], S_NAME),
                             f"https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF/resolve/{'0' * 40}/{S_NAME}")
            self.assertIn("Ling-3.2-air-Maya-S (37 GB), Ling-3.2-air-Maya-M (46 GB), Ling-3.2-air-Maya-L (59 GB)", maya.ling_about())
        p1, p2 = with_manifest(manifest(""))           # (nothing pinned: the row says what runs, no sizes)
        with p1, p2:
            self.assertNotIn("Ling-3.2-air-Maya-S", maya.ling_about())


class Picker(unittest.TestCase):
    def rows(self, prev=None, backend="cuda"):
        got = {}

        def pick(title, intro, opts, default, yes, *x):
            got.update(rows=[o[0] for o in opts], mark={o[0]: o[1] for o in opts},
                       about={o[0]: o[2] for o in opts}, default=default)
            return default
        with mock.patch.object(maya, "choose", pick), mock.patch.object(maya.S, "gpus", return_value=[]):
            fam = maya.choose_family(args(model=None, backend=backend), prev or {})
        return got, fam

    def test_its_row_in_the_question_and_picked(self):
        """The row is where FAMILIES says it (between Hy4-Flash and Inkling 2 Mini, whose row stays the last) and its
        words say what runs - and since the engine builds (L0) an NVIDIA PC gets the row plain, so a Ling config of
        before is the default again; the AMD hold is the one that stays (its next test)."""
        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2:
            got, _ = self.rows()
            self.assertEqual(got["rows"][got["rows"].index("Ling-3.2-air") + 1], "Inkling 2 Mini")
            for part in ("inclusionAI's Ling-3.2-air", "Ling-3.2-air-Maya-S (37 GB)", "Linux and Windows",
                         "thinking on or off", "several conversations at once"):
                self.assertIn(part, got["about"]["Ling-3.2-air"])
            self.assertIn("Ling-3.2-air-Maya-M (46 GB)", got["about"]["Ling-3.2-air"])
            self.assertIn("Ling-3.2-air-Maya-L (59 GB)", got["about"]["Ling-3.2-air"])
            self.assertEqual(got["mark"]["Ling-3.2-air"], "new")   # (no mark on NVIDIA: family_unavailable -> None)
            got, fam = self.rows({"exe": "/b/saguaro-ling", "installer": {"family": "ling"}})
            self.assertEqual((got["rows"][got["default"]], fam), ("Ling-3.2-air", "ling"))

    def test_its_row_is_offered_on_amd(self):
        """1.2.8 (L6): the HIP build ran on an RX 9070 XT (setup, load, a 2K answer) - the AMD row is plain like NVIDIA's"""
        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2, mock.patch.object(maya, "WIN", False):
            self.assertIsNone(maya.family_unavailable("ling", "hip"))
            got, _ = self.rows(backend="hip")
            self.assertEqual(got["mark"]["Ling-3.2-air"], "new")

    def test_the_other_rows_are_as_before(self):
        p1, p2 = with_manifest(manifest(""))
        with p1, p2:
            before, _ = self.rows()
        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2:
            after, _ = self.rows()
        self.assertEqual([r for r in after["rows"] if r != "Ling-3.2-air"],
                         [r for r in before["rows"] if r != "Ling-3.2-air"])
        for r in before["rows"]:
            if r != "Ling-3.2-air":
                self.assertEqual(after["about"][r], before["about"][r])

    def test_the_size_chosen(self):
        pc = {"gpus": [{"index": 0, "vram_gb": 32.0}]}
        self.assertEqual(maya.ling_choose_quant(args(ling_quant="maya-s"), pc, {}), "maya-s")
        self.assertIsNone(maya.ling_choose_quant(args(model_dir="/x"), pc, {}))
        before = {"exe": "/b/saguaro-ling", "installer": {"family": "ling", "ling_quant": "maya-s"}}
        self.assertEqual(maya.ling_choose_quant(args(), pc, before), "maya-s")
        own = {"exe": "/b/saguaro-ling", "installer": {"family": "ling", "quant": "local", "model_dir": "/x"}}
        self.assertIsNone(maya.ling_choose_quant(args(), pc, own))
        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2, mock.patch.object(maya, "mem_gb", lambda: (128.0, 100.0)):   # (the largest that fits: Maya-L)
            self.assertEqual(maya.ling_choose_quant(args(), pc, {}), "maya-l")
        with p1, p2, mock.patch.object(maya, "mem_gb", lambda: (24.0, 20.0)):     # (Maya-M's room, not Maya-L's)
            self.assertEqual(maya.ling_choose_quant(args(), pc, {}), "maya-m")
        small = {"gpus": [{"index": 0, "vram_gb": 8.0}]}
        with p1, p2, mock.patch.object(maya, "mem_gb", lambda: (36.0, 30.0)):     # (room for Maya-S only: Maya-S)
            self.assertEqual(maya.ling_choose_quant(args(), small, {}), "maya-s")
        p1, p2 = with_manifest(manifest(""))
        with p1, p2, self.assertRaises(SystemExit):    # (nothing downloadable and nothing named: said, with the way)
            maya.ling_choose_quant(args(), pc, {})


class Steps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.said = []
        for name in ("ok", "say", "step", "warn"):
            p = mock.patch.object(maya, name, lambda *a, **kw: self.said.append(" ".join(map(str, a))))
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(maya, "rotational", lambda d: False)
        p.start()
        self.addCleanup(p.stop)

    def test_windows_nvidia_passes_step_one_amd_unsupported_refused(self):
        """A Windows PC with an NVIDIA card goes on to step 2; an AMD card saguaro-ling has no kernels for is refused
        in one line.  (1.3.6 lifted the blanket "AMD on Windows runs on Linux only" refusal - a valid RDNA 3 / 3.5 / 4
        card on Windows is offered, as under Linux; this hip card has no arch, so the card rule refuses it.)"""
        class Step2(Exception):
            pass

        def choose(*a, **kw):
            raise Step2

        for backend, gpus in (("cuda", [{"vram_gb": 8.0, "cc": 86}]), ("hip", [{"vram_gb": 24.0}])):
            with mock.patch.object(maya, "WIN", True), \
                    mock.patch.object(maya, "check_pc", lambda a, *x, **k: {"backend": backend, "gpus": gpus}), \
                    mock.patch.object(maya, "mem_gb", lambda: (64.0, 60.0)), \
                    mock.patch.object(maya, "ling_choose_quant", choose), \
                    mock.patch.object(maya, "fail", lambda *m: (_ for _ in ()).throw(SystemExit(" ".join(m)))):
                if backend == "cuda":
                    with self.assertRaises(Step2):
                        maya.set_up_ling(args(), {})
                else:
                    with self.assertRaises(SystemExit) as cm:
                        maya.set_up_ling(args(), {})
                    self.assertIn("AMD", str(cm.exception.code))

    def small_table(self, revision=""):
        """The table with a small file in the size's place: its real size and sha256."""
        body = b"GGUF" + b"\1" * 252
        man = manifest(revision)
        man["quants"]["Ling-3.2-air-Maya-S"]["files"] = {S_NAME: [len(body), hashlib.sha256(body).hexdigest()]}
        return man, body

    def test_model_step_checks_the_sha256(self):
        man, body = self.small_table()
        d = self.root / "m"
        d.mkdir()
        p1, p2 = with_manifest(man)
        with p1, p2:
            (d / S_NAME).write_bytes(body)
            self.assertEqual(maya.ling_model_step(args(), d, "maya-s"), d / S_NAME)
            (d / S_NAME).write_bytes(b"GGUF" + b"\2" * 252)   # (the same size, other bytes)
            os.utime(d / S_NAME, ns=(0, 0))   # (NOTE 3 item 5 / REPORT-int-14b item 6 / NITS-141 A1: on ZFS this rewrite can land in the verified write's mtime tick; sha256_checked's record now carries ctime_ns and inode, which catch it either way - the mtime is set explicitly so the size + mtime fields alone never carry the hit)
            with self.assertRaises(SystemExit):
                maya.ling_model_step(args(), d, "maya-s")

    def test_model_step_before_and_after_the_upload(self):
        d = self.root / "m"
        d.mkdir()
        man, body = self.small_table()
        p1, p2 = with_manifest(man)
        with p1, p2, mock.patch.object(maya, "offer_download") as offer:
            with self.assertRaises(SystemExit):        # (not pinned yet: nothing is downloaded, the way is said)
                maya.ling_model_step(args(), d, "maya-s")
            offer.assert_not_called()
        man, body = self.small_table("0" * 40)
        p1, p2 = with_manifest(man)

        def fetch(a, label, folder, files, m):
            self.assertEqual((m["repo"], m["revision"]), ("peasantsmith/Ling-3.2-air-Maya-GGUF", "0" * 40))
            files[0].write_bytes(body)
            return True
        with p1, p2, mock.patch.object(maya, "offer_download", fetch):
            self.assertEqual(maya.ling_model_step(args(), d, "maya-s"), d / S_NAME)
        with p1, p2, mock.patch.object(maya, "offer_download", lambda *a: False):
            (d / S_NAME).unlink()
            self.assertIsNone(maya.ling_model_step(args(), d, "maya-s"))   # (declined)

    def test_model_step_with_the_users_own_file(self):
        d = self.root / "own"
        d.mkdir()
        with self.assertRaises(SystemExit):
            maya.ling_model_step(args(), d, None)
        (d / "Ling-3.2-air-Q8_0-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\0" * 60)
        (d / "Ling-3.2-air-Q8_0-00002-of-00002.gguf").write_bytes(b"GGUF" + b"\0" * 28)
        (d / "Ling-3.2-air-mmproj-BF16.gguf").write_bytes(b"GGUF")
        got = maya.ling_model_step(args(), d, None)
        self.assertEqual(got.name, "Ling-3.2-air-Q8_0-00001-of-00002.gguf")
        self.assertAlmostEqual(maya.ling_gguf_gib(got) * LINGF.GIB, 96.0)   # (both shards, not the vision file)

    def small_vision(self):
        """The table with a small file in the vision file's place: its real size and sha256."""
        body = b"GGUF" + b"\3" * 124
        man = manifest("0" * 40)
        man["vision"]["files"] = {V_NAME: [len(body), hashlib.sha256(body).hexdigest()]}
        return man, body

    def test_vision_fresh_downloads_from_our_repo(self):
        """Nothing on the disk: the vision file from the repo, the pinned commit, folder vision/, beside the model;
        sha256-checked; --mmproj names it.  A declined download: text only."""
        d = self.root / "m"
        d.mkdir()
        (d / S_NAME).write_bytes(b"GGUF")
        man, body = self.small_vision()
        seen = []

        def offer(a, label, folder, files, m):
            seen.append((m["repo"], m["revision"], m["folder"], folder, [f.name for f in files]))
            files[0].write_bytes(body)
            return True
        p1, p2 = with_manifest(man)
        with p1, p2, mock.patch.object(maya, "offer_download", offer):
            self.assertEqual(maya.ling_vision_step(args(), d), d / V_NAME)
            self.assertEqual(seen, [("peasantsmith/Ling-3.2-air-Maya-GGUF", man["vision"]["revision"], "vision", d,
                                     [V_NAME])])
            self.assertEqual(maya.ling_vision_step(args(), d), d / V_NAME)   # (there now: not downloaded again)
            self.assertEqual(len(seen), 1)
        (d / V_NAME).unlink()
        with p1, p2, mock.patch.object(maya, "offer_download", lambda *a: False):
            self.assertIsNone(maya.ling_vision_step(args(), d))
        self.assertTrue(any("not downloaded" in x for x in self.said))

    def test_vision_off_with_no_vision(self):
        d = self.root / "m"
        d.mkdir()
        (d / V_NAME).write_bytes(b"GGUF")
        man, _ = self.small_vision()
        p1, p2 = with_manifest(man)
        with p1, p2, mock.patch.object(maya, "offer_download") as offer:
            self.assertIsNone(maya.ling_vision_step(args(no_vision=True), d))
            offer.assert_not_called()

    def test_vision_file_already_beside_the_model_is_kept(self):
        """An mmproj beside the model under another name (an earlier one, or the user's own): used as it is, nothing
        downloaded.  The table naming no vision file: the one beside the model, else text only."""
        d = self.root / "m"
        d.mkdir()
        (d / S_NAME).write_bytes(b"GGUF")
        man, _ = self.small_vision()
        p1, p2 = with_manifest(man)
        with p1, p2, mock.patch.object(maya, "offer_download") as offer:
            (d / "mmproj-BF16.gguf").write_bytes(b"GGUF mine")
            self.assertEqual(maya.ling_vision_step(args(), d), d / "mmproj-BF16.gguf")
            offer.assert_not_called()
        none = manifest("0" * 40)
        none["vision"]["files"] = {}
        p1, p2 = with_manifest(none)
        with p1, p2, mock.patch.object(maya, "offer_download") as offer:
            self.assertEqual(maya.ling_vision_step(args(), d), d / "mmproj-BF16.gguf")
            (d / "mmproj-BF16.gguf").unlink()
            self.assertIsNone(maya.ling_vision_step(args(), d))
            offer.assert_not_called()

    def test_vision_sha256_checked(self):
        """The table's file whole but with other bytes: removed, and the setup stops (the next run downloads it)."""
        d = self.root / "m"
        d.mkdir()
        man, body = self.small_vision()
        (d / V_NAME).write_bytes(b"GGUF" + b"\4" * 124)   # (the same size, other bytes)
        p1, p2 = with_manifest(man)
        with p1, p2, mock.patch.object(maya, "offer_download") as offer, self.assertRaises(SystemExit):
            maya.ling_vision_step(args(), d)
        offer.assert_not_called()
        self.assertFalse((d / V_NAME).exists())

    def test_tokenizer_with_the_models_own_template(self):
        d = self.root / "m"
        d.mkdir()
        gguf = d / S_NAME
        gguf.write_bytes(b"GGUF" + b"\0" * 60)
        runs = []

        def run(cmd, **kw):
            runs.append([str(c) for c in cmd])
            out = Path(cmd[cmd.index("--out") + 1]) / "tokenizer"
            out.mkdir(parents=True, exist_ok=True)
            (out / "vocab.json").write_text("{}", encoding="utf-8")
            (out / "chat_template.jinja").write_bytes(Path(cmd[cmd.index("--chat-template") + 1]).read_bytes())
            return SimpleNamespace(returncode=0)
        with mock.patch.object(maya, "run", run):
            tok = maya.ling_tokenizer_step(args(), d, gguf)
            self.assertEqual(tok, d / "saguaro-ling" / "tokenizer")
            cmd = runs[0]
            self.assertEqual(cmd[cmd.index("--chat-template") + 1], str(ROOT / "tools" / "ling" / "chat_template.jinja"))
            self.assertIn("--check", cmd)
            self.assertEqual((tok / "chat_template.jinja").read_bytes(), maya.LING_TEMPLATE.read_bytes())
            maya.ling_tokenizer_step(args(), d, gguf)   # (nothing changed: not exported again)
            self.assertEqual(len(runs), 1)
            (d / "chat_template.jinja").write_text("{# mine #}", encoding="utf-8")   # (the folder's own wins)
            tok = maya.ling_tokenizer_step(args(), d, gguf)
            self.assertEqual(len(runs), 2)
            self.assertEqual((tok / "chat_template.jinja").read_text(encoding="utf-8"), "{# mine #}")

    def test_the_template_is_the_official_text(self):
        """tools/ling/chat_template.jinja: a three-line licence comment, then inclusionAI's chat_template.jinja byte
        for byte (its sha256 as published with the model)."""
        body = maya.LING_TEMPLATE.read_bytes().split(b"\n", 3)
        self.assertTrue(body[0].startswith(b"{#-") and body[2].rstrip().endswith(b"-#}"))
        self.assertEqual(hashlib.sha256(body[3]).hexdigest(),
                         "dbb08479531af61d736c16f92a8271f66eced23c8f4b403c808352e5b2631875")

    def write(self, a, prev=None, key="maya-s", ctx=32768, drafting="auto", mmproj=True, gpus=1, meta=None, pc=None,
              backend=None):
        """write_config_ling on a throwaway repo.  backend=None keeps the old shape (LING_EXE pinned to build/); with
        a backend the real select_build_backend runs instead, so the config's "exe" is the path that backend gives."""
        td = self.root
        fake_root = td / "repo"
        (fake_root / "data").mkdir(parents=True, exist_ok=True)
        gguf = td / S_NAME
        gguf.write_bytes(b"GGUF")
        mm = td / "Ling-3.2-air-mmproj-BF16.gguf"
        mm.write_bytes(b"GGUF")
        tok = td / "tok"
        tok.mkdir(exist_ok=True)
        pc = pc or {"backend": "cuda", "gpus": [{"index": 3 + i, "vram_gb": 24.0, "cc": 86} for i in range(gpus)]}
        with mock.patch.object(maya, "ROOT", fake_root), \
                mock.patch.object(maya, "LING_PROFILE", fake_root / "data" / "none.bin"), \
                mock.patch.object(maya, "write_run_script", return_value=fake_root / "run.sh"):
            if backend is None:
                p = mock.patch.object(maya, "LING_EXE", fake_root / "build" / "saguaro-ling")
                p.start()
                self.addCleanup(p.stop)
            else:
                self.select_backend(backend)
            p = maya.write_config_ling(a, pc, meta or {}, gguf, tok, ctx, "f16", drafting, td, td,
                                       mm if mmproj else None, maya.ling_table(key) or "local", prev or {}, key)
        return p, json.loads(p.read_text(encoding="utf-8"))

    def select_backend(self, backend: str) -> Path:
        """select_build_backend for real on a throwaway ROOT (every path it reassigns is put back after the test):
        this is what the setup itself does in check_pc, and what an engine path is supposed to follow."""
        saved = {n: getattr(maya, n) for n in ("BUILD", "EXE", "STAMP", "DS4_EXE", "MM3_EXE", "HY4_EXE", "IK2_EXE",
                                              "LING_EXE")}

        def restore():
            for n, v in saved.items():
                setattr(maya, n, v)
        self.addCleanup(restore)
        (self.root / "repo").mkdir(parents=True, exist_ok=True)
        p = mock.patch.object(maya, "ROOT", self.root / "repo")
        p.start()
        self.addCleanup(p.stop)
        maya.select_build_backend(backend)
        return self.root / "repo"

    def test_the_config(self):
        p1, c1 = self.write(args(port=8099), meta={"lib_dirs": ["/cuda/lib64"]})
        self.assertEqual(p1.name, "saguaro-ling-3.2-air-maya-s.json")
        self.assertEqual(c1["port"], 8099)
        self.assertEqual(c1["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(c1["reasoning_effort"], "high")
        self.assertEqual(c1["lib_dirs"], ["/cuda/lib64"])
        self.assertEqual(c1["model_name"], "ling-3.2-air")
        self.assertEqual(c1["gpu"], [3])
        inst = c1["installer"]
        self.assertEqual((inst["family"], inst["ling_quant"], inst["quant"], inst["drafting"]),
                         ("ling", "maya-s", "Ling-3.2-air-Maya-S", "auto"))
        ar = c1["args"]
        self.assertEqual(ar[:5], ["--serve", "--gguf", str(self.root / S_NAME), "--max-context", "32768"])
        self.assertEqual(ar[ar.index("--kv") + 1], "fp16")
        self.assertEqual(ar[ar.index("--drafting") + 1], "auto")
        self.assertIn("--mmproj", ar)
        self.assertIn("--cal-file", ar)
        self.assertNotIn("--gpus", ar)                 # (one GPU: the engine's own)
        self.assertNotIn("--parallel", ar)             # (L9: nothing asked: one conversation, the flag stays off)
        self.assertIn("--restore-dir", ar)             # (conversations kept by default: the folder beside the model)
        self.assertEqual(ar[ar.index("--restore-dir") + 1], str(self.root / "saguaro-ling" / "restore-points"))
        self.assertNotIn("restore_dir", inst)
        self.assertEqual(Q.config_label(c1), "Ling-3.2-air · Maya-S")
        self.assertEqual(Q.model_defaults(c1), (c1["sampling"], c1["reasoning_effort"]))

    def test_the_ram_answer_is_the_cap(self):
        """shared-mode-134 S1: a 64 GB PC, one 24 GB card, a 60 GiB model - a 16 GB answer caps the RAM tier at
        14 GiB (--ram-cap-gib), over a cap the config before wrote; a model the cards hold is not asked."""
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 24.0, "cc": 86}]}
        with contextlib.redirect_stdout(io.StringIO()):
            rb = maya.ling_ram_question(args(ram_budget_gib=16, yes=True), pc, 64.0, [24.0], 60.0, {})
            self.assertEqual(maya.ling_ram_question(args(yes=True), pc, 64.0, [24.0], 20.0, {}), (None, None, None))
        self.assertEqual(rb[0], 14.0)
        self.assertEqual(rb[1]["recipe"]["flag"], "--ram-cap-gib")
        _, c1 = self.write(args())
        c1["args"] += ["--ram-cap-gib", "30"]
        (self.root / "repo" / "saguaro-ling-3.2-air-maya-s.json").write_text(json.dumps(c1), encoding="utf-8")
        _, c2 = self.write(args(ling_rb=rb))
        ar = c2["args"]
        self.assertEqual(ar.count("--ram-cap-gib"), 1)
        self.assertEqual(ar[ar.index("--ram-cap-gib") + 1], "14")
        self.assertEqual(c2["installer"]["ram_budget_gib"], 16)

    def test_a_setup_again_keeps_the_users_choices(self):
        _, c1 = self.write(args(port=8099))
        p = self.root / "repo" / "saguaro-ling-3.2-air-maya-s.json"
        c1["args"] += ["--cpu-threads", "12", "--restore-dir", "/r"]
        c1.update(api_key="k", env={"LING_WATCHDOG_S": "9"},
                  sampling={"temperature": 0.2}, reasoning_effort="none")
        p.write_text(json.dumps(c1), encoding="utf-8")
        _, c2 = self.write(args(), ctx=65536, drafting="off", mmproj=False, gpus=3)
        ar = c2["args"]
        self.assertEqual((c2["port"], c2["api_key"]), (8099, "k"))
        self.assertEqual(c2["env"], {"LING_WATCHDOG_S": "9"})
        self.assertEqual(ar[ar.index("--cpu-threads") + 1], "12")
        self.assertEqual(ar[ar.index("--restore-dir") + 1], "/r")   # (the user's own opt-in stays)
        self.assertEqual(ar[ar.index("--max-context") + 1], "65536")
        self.assertEqual(ar[ar.index("--drafting") + 1], "off")
        self.assertEqual(ar[ar.index("--gpus") + 1], "0,1,2")
        self.assertEqual(c2["gpu"], [3, 4, 5])
        self.assertNotIn("--mmproj", ar)
        # (the model's own sampling and level every setup, as for every model)
        self.assertEqual((c2["sampling"], c2["reasoning_effort"]),
                         ({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "high"))

    def test_a_config_a_size_and_one_for_the_users_own_file(self):
        p1, _ = self.write(args())
        p2, c2 = self.write(args(), key=None)
        self.assertEqual((p1.name, p2.name), ("saguaro-ling-3.2-air-maya-s.json", "saguaro-ling-3.2-air.json"))
        self.assertTrue(p1.exists() and p2.exists())
        self.assertNotIn("ling_quant", c2["installer"])
        self.assertEqual(c2["installer"]["quant"], "local")

    def test_amd_linux_builds_the_hip_engine(self):
        # an AMD APU under Linux: the PC check is the HIP one (the family named), the fit counts the APU's memory,
        # and step 4 compiles saguaro-ling for that PC
        pc = {"backend": "hip", "archs": ["gfx1151"], "gpus": [{"index": 0, "name": "AMD Radeon 8065S",
                                                               "arch": "gfx1151", "vram_gb": 0.5, "vendor": "amd"}]}
        seen = {}

        class Built(Exception):
            pass

        def build(a, pc_, llama, target):
            seen["build"] = (pc_["backend"], target)
            raise Built

        def check(a, family="glm", *rest, **kw):
            seen["family"] = family
            return pc

        p1, p2 = with_manifest(manifest("0" * 40))
        with p1, p2, mock.patch.object(maya, "check_pc", check), mock.patch.object(maya, "WIN", False), \
                mock.patch.object(maya, "mem_gb", lambda: (187.0, 170.0)), \
                mock.patch.object(maya, "ik2_amd_room", return_value=168.0), \
                mock.patch.object(maya, "tools_step", return_value=Path("/llama")), \
                mock.patch.object(maya, "build_step", build), self.assertRaises(Built):
            maya.set_up_ling(args(backend="hip", ling_quant="maya-s", models_dir=str(self.root)), {})
        self.assertEqual(seen, {"family": "ling", "build": ("hip", "saguaro-ling")})
        # on Windows an AMD PC is offered too (1.3.6): the same card rules, and step 4 compiles saguaro-ling for it -
        # builds on Windows, not yet run there with a graphics card
        with mock.patch.object(maya, "check_pc", check), mock.patch.object(maya, "WIN", True), \
                mock.patch.object(maya, "mem_gb", lambda: (64.0, 50.0)), \
                mock.patch.object(maya, "tools_step", return_value=Path("/llama")), \
                mock.patch.object(maya, "build_step", build), self.assertRaises(Built):
            maya.set_up_ling(args(backend="hip", ling_quant="maya-s"), {})

    def test_amd_config_keeps_room_free(self):
        apu = {"backend": "hip", "gpus": [{"index": 0, "name": "AMD Radeon 8065S", "arch": "gfx1151", "vram_gb": 0.5,
                                           "vendor": "amd"}]}
        with mock.patch.object(maya, "mem_gb", lambda: (187.0, 170.0)):
            p, c = self.write(args(backend="hip"), pc=apu, meta={"lib_dirs": ["/opt/rocm/lib"]})
        self.assertEqual(c["backend"], "hip")
        self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1], "18.7")   # (max(8 GB, 10% of the RAM))
        p.unlink()                                      # (a fresh setup each: a setup again keeps the value before)
        card = {"backend": "hip", "gpus": [{"index": 0, "name": "Radeon RX 7900 XT", "arch": "gfx1100",
                                            "vram_gb": 20.0, "vendor": "amd"}]}
        p, c = self.write(args(backend="hip"), pc=card)
        self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1],
                         f"{maya.gpu_reserve_mib(card['gpus']) / 1024.0:.1f}")   # (what the engines leave its desktop)
        p.unlink()
        _, c = self.write(args())                       # (NVIDIA: as before, the engine's own default)
        self.assertNotIn("--reserve-gb", c["args"])

    def test_the_kept_reserve_notice_stays_off_the_apu_and_off_a_fresh_setup(self):
        """1.3.11 hotfix item 4 (the review's MAJOR): Ling's APU reserve is deliberately RAM-based (max(8 GB, 10% of
        the RAM)), not the display rule's, and saguaro-ling's engine takes no --vram-reserve-mib - so a fresh APU
        setup, and a setup again on the same APU (the setup writes its RAM-based figure back; nothing is kept), say
        nothing; the notice fired on every Ling APU setup, claiming the value this very setup wrote was the config
        before's kept reserve, with advice the engine would ignore.  A --reserve-gb set by hand on a discrete card,
        which a setup again keeps, says it - through the config's own flag, never --vram-reserve-mib."""
        apu = {"backend": "hip", "gpus": [{"index": 0, "name": "AMD Radeon 8065S", "arch": "gfx1151", "vram_gb": 0.5,
                                           "vendor": "amd"}]}
        said = []
        with mock.patch.object(maya, "mem_gb", lambda: (187.0, 170.0)), \
                mock.patch.object(maya, "ok", lambda msg: said.append(msg)):
            p, c = self.write(args(backend="hip"), pc=apu, meta={"lib_dirs": ["/opt/rocm/lib"]})
            self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1], "18.7")   # (max(8 GB, 10% of the RAM))
            self.assertFalse(any("MiB stands" in s for s in said), said)   # (a fresh setup keeps nothing)
            said.clear()
            _, c = self.write(args(backend="hip"), pc=apu)
            self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1], "18.7")
            self.assertFalse(any("MiB stands" in s for s in said), said)   # (the setup again: the same figure, nothing kept)
            p.unlink()
            card = {"backend": "hip", "gpus": [{"index": 0, "name": "Radeon RX 7900 XT", "arch": "gfx1100",
                                                "vram_gb": 20.0, "vendor": "amd"}]}
            _, c = self.write(args(backend="hip"), pc=card)
            self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1], "3.0")
            c["args"][c["args"].index("--reserve-gb") + 1] = "1.0"
            p.write_text(json.dumps(c), encoding="utf-8")
            said.clear()
            _, c = self.write(args(backend="hip"), pc=card)
            self.assertEqual(c["args"][c["args"].index("--reserve-gb") + 1], "1.0")   # (kept: no silent change)
            line = next((s for s in said if "MiB stands" in s), None)
            self.assertIsNotNone(line, said)
            self.assertIn("edit the config's --reserve-gb", line)
            self.assertNotIn("--vram-reserve-mib 3072", line)   # (the engine has no such setting: it is not advised)

    def test_the_engine_path_follows_the_backend(self):
        """The card fix: an AMD build lands in build-hip (as every other family's does), so Ling's engine path has to
        follow the backend too - select_build_backend left LING_EXE on build/, which is the one file nothing wrote."""
        root = self.select_backend("hip")
        self.assertEqual(maya.LING_EXE, root / "build-hip" / "saguaro-ling")
        self.assertEqual(maya.exe_for_target(maya.LING_TARGET), root / "build-hip" / "saguaro-ling")
        maya.select_build_backend("cuda")               # (NVIDIA and the Mac keep the folders they had)
        self.assertEqual(maya.LING_EXE, root / "build" / "saguaro-ling")
        self.assertEqual(maya.exe_for_target(maya.LING_TARGET), root / "build" / "saguaro-ling")

    def build_writes_the_engine(self, conf, build, *rest, **kw):
        """cmake_steps's stand-in: the compiler writes the target's program into the folder it was configured with."""
        exe = maya.BUILD / build[build.index("--target") + 1]
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("ELF")
        return None

    def test_the_amd_build_says_the_file_it_built(self):
        """mortar 12-02: 'Compiling Saguaro for AMD gfx1201 ...', '[ok] engine compiled: build/saguaro-ling' - a file
        the HIP build never wrote (it wrote build-hip/saguaro-ling) - and step 4's 'the engine was not built' on the
        same wrong path.  One path now, and it is the file the build really produced."""
        root = self.select_backend("hip")
        rocm = root / "rocm"
        pc = {"backend": "hip", "archs": ["gfx1201"], "rocm": str(rocm), "gpus": [{"index": 0}]}
        with mock.patch.object(maya, "WIN", False), \
                mock.patch.object(maya, "pick_cmake", return_value="cmake"), \
                mock.patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                mock.patch.object(maya, "hip_toolchain", return_value=(rocm, rocm / "llvm/bin/clang++",
                                                                       rocm / "bin", {})), \
                mock.patch.object(maya, "cmake_steps", side_effect=self.build_writes_the_engine) as steps:
            meta = maya.compile_engine_hip(pc, root / "llama", "source-sha", target=maya.LING_TARGET)
        conf, build_cmd = steps.call_args.args[:2]
        self.assertEqual(str(root / "build-hip"), conf[conf.index("-B") + 1])      # (configured into the HIP folder)
        self.assertEqual(build_cmd[build_cmd.index("--target") + 1], maya.LING_TARGET)
        self.assertEqual([s for s in self.said if s.startswith("engine compiled:")],
                         [f"engine compiled: {root / 'build-hip' / 'saguaro-ling'}"])
        self.assertTrue(maya.LING_EXE.is_file())                       # (step 4's exists() now finds it)
        self.assertEqual(maya.exe_for_target(maya.LING_TARGET), maya.LING_EXE)
        self.assertEqual((meta["backend"], meta["targets"]), ("hip", ["saguaro-ling"]))

    def test_the_amd_config_names_the_hip_engine(self):
        """And the config it writes starts that same file: a server started from a config pointing at build/ would
        find no engine on an AMD PC."""
        card = {"backend": "hip", "gpus": [{"index": 0, "name": "Radeon RX 9070 XT (gfx1201)", "arch": "gfx1201",
                                           "vram_gb": 16.0, "vendor": "amd"}]}
        p, c = self.write(args(backend="hip"), pc=card, backend="hip")
        self.assertEqual(c["exe"], str(self.root / "repo" / "build-hip" / "saguaro-ling"))
        p.unlink()
        _, c = self.write(args())                   # (NVIDIA: unchanged - the engine in build/)
        self.assertEqual(c["exe"], str(self.root / "repo" / "build" / "saguaro-ling"))

    def test_memory_for_the_fit(self):
        # NVIDIA: the cards' VRAM and the PC's RAM, as before
        nv = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32.0, "cc": 70}, {"index": 1, "vram_gb": 24.0}]}
        self.assertEqual(maya.ling_memory(nv, 183.0), ([32.0, 24.0], 183.0))
        # an AMD card: its VRAM less what the engines leave the desktop
        card = {"backend": "hip", "gpus": [{"index": 0, "name": "Radeon RX 7900 XT", "arch": "gfx1100",
                                            "vram_gb": 20.0, "vendor": "amd"}]}
        v, ram = maya.ling_memory(card, 64.0)
        self.assertAlmostEqual(v[0], 20.0 - maya.gpu_reserve_mib(card["gpus"]) / 1024.0)
        self.assertEqual(ram, 64.0)
        # an APU (Gorgon Halo): the GPU's share of the one memory, and only the rest of the RAM beside it
        apu = {"backend": "hip", "gpus": [{"index": 0, "name": "AMD Radeon 8065S", "arch": "gfx1151", "vram_gb": 0.5,
                                           "vendor": "amd"}]}
        with mock.patch.object(maya, "ik2_amd_room", return_value=168.0):
            v, ram = maya.ling_memory(apu, 187.0)
        self.assertEqual(v, [168.0])
        self.assertAlmostEqual(ram, 19.0)
        word, _ = LINGF.verdict(v, ram, 32768, "f16", "Ling-3.2-air-Maya-S")
        self.assertEqual(word, "fits")
        self.assertTrue(LINGF.plan(v, 32768, "f16", "Ling-3.2-air-Maya-S", ram_gb=ram)["resident"])

    def test_the_context_offer_and_its_words(self):
        """L8: the menu offers 524288 and 1048576 past Ling's trained 262,144 (tools/ling_fit.py's CONTEXTS), and
        step 2 says plainly - the way ERNIE's setup says it (set_up_ernie) - that past the model's trained reach
        the answer is extrapolation: with the elastic K/V (CUDA always; AMD too since L11 grew it on ROCm's
        virtual memory, src/ling/ling_vmm.hpp) costing a start only its span, and on an APU - where the engine's
        gate keeps the static caches - with the ceiling's cache standing in VRAM from the start.  A size at or
        under the trained reach is said as before, without the note."""
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 24.0, "cc": 86}]}

        class Step3(Exception):
            pass

        def tools(*a, **kw):
            raise Step3

        def run(ctx, pc_=pc, room=None):
            self.said.clear()
            p1, p2 = with_manifest(manifest("0" * 40))
            with contextlib.ExitStack() as st:
                st.enter_context(p1)
                st.enter_context(p2)
                st.enter_context(mock.patch.object(maya, "check_pc", lambda a, *x, **k: pc_))
                st.enter_context(mock.patch.object(maya, "mem_gb", lambda: (128.0, 120.0)))
                if room is not None:   # (an APU's one memory: ling_memory asks ik2_amd_room for its share)
                    st.enter_context(mock.patch.object(maya, "ik2_amd_room", lambda *a, **k: room))
                st.enter_context(mock.patch.object(maya, "tools_step", tools))
                with self.assertRaises(Step3):
                    maya.set_up_ling(args(ling_quant="maya-s", context=ctx), {})

        run(1048576)
        said = " | ".join(self.said)
        self.assertIn("context: 1048576 tokens", said)
        self.assertIn("elastic YaRN past the trained 262,144", said)
        self.assertIn("past the model's trained reach the answer is extrapolation", said)
        self.assertIn("elastic K/V costs a start only 4,096 positions", said)
        self.assertNotIn("not elastic yet", said)                        # (NVIDIA: the K/V is the elastic one)
        run(524288, {"backend": "hip", "gpus": [{"index": 0, "name": "Radeon RX 7900 XT", "arch": "gfx1100",
                                                 "vram_gb": 24.0, "vendor": "amd"}]})
        said = " | ".join(self.said)
        self.assertIn("context: 524288 tokens", said)
        self.assertIn("past the model's trained reach the answer is extrapolation", said)
        # L11: the HIP engine grows its K/V on ROCm's virtual memory where the build has the API, so the setup
        # reads a discrete AMD card the NVIDIA one does - the elastic words, the fit charged the start span
        self.assertIn("elastic K/V costs a start only 4,096 positions", said)
        self.assertNotIn("not elastic yet", said)
        run(524288, {"backend": "hip", "gpus": [{"index": 0, "name": "AMD Radeon 8065S", "arch": "gfx1151",
                                                 "vram_gb": 0.5, "vendor": "amd"}]}, room=168.0)
        said = " | ".join(self.said)
        # an APU: the engine's gate keeps the caches static ("an APU's VRAM is RAM") and the setup says the
        # ceiling's cache stands in VRAM from the start, as the engine will do
        self.assertIn("context: 524288 tokens", said)
        self.assertIn("an APU's VRAM is RAM, so the engine keeps its caches static", said)
        self.assertNotIn("elastic K/V costs a start", said)
        run(262144)
        self.assertFalse(any("extrapolation" in s for s in self.said))
        self.assertFalse(any("elastic" in s for s in self.said))
        self.assertTrue(any("context: 262144 tokens" in s for s in self.said))

    def test_the_config_takes_a_1m_ceiling(self):
        """A past-trained context lands in the config as the engine's --max-context (nothing else about the
        config changes: the YaRN rides elastic inside the engine, no flag is written)."""
        _, c = self.write(args(), ctx=1048576)
        ar = c["args"]
        self.assertEqual(ar[ar.index("--max-context") + 1], "1048576")

    def test_drafting(self):
        self.assertEqual(maya.ling_drafting(args(), []), "auto")
        self.assertEqual(maya.ling_drafting(args(drafting="off"), ["--drafting", "auto"]), "off")
        self.assertEqual(maya.ling_drafting(args(drafting="on"), []), "mtp")
        self.assertEqual(maya.ling_drafting(args(drafting="measure"), []), "auto")
        self.assertEqual(maya.ling_drafting(args(), ["--drafting", "off"]), "off")   # (the config before's)
        self.assertEqual(maya.ling_drafting(args(), ["--drafting", "mtp"]), "mtp")

    def test_reset_ling_calibration(self):
        cf = self.root / "ling-calibration.txt"
        cf.write_text("key\tmode=gpu\n", encoding="utf-8")
        cfg = {"installer": {"family": "ling", "cal_file": str(cf)}}
        self.assertTrue(maya.reset_ling_calibration(cfg))
        self.assertFalse(cf.exists())

    def test_several_answers_at_once(self):
        """L9: ling joined PARALLEL_FAMILIES - check_parallel no longer refuses it - and ling_parallel writes the
        number the card backs on ONE GPU, refusing a split and a number that does not fit; the config carries the
        flag only when it is above one."""
        maya.check_parallel(args(parallel=2), "ling")          # (supported now: no raise)
        self.assertIn("ling", maya.PARALLEL_FAMILIES)
        # a 24 GB card with the default expert set leaves pool room: several conversations fit at 32K
        self.assertGreater(maya.ling_parallel(args(parallel=2), [], [24.0], 32768, "f16"), 1)
        self.assertEqual(maya.ling_parallel(args(), [], [24.0], 32768, "f16"), 1)        # (nothing asked: solo)
        self.assertEqual(maya.ling_parallel(args(), ["--parallel", "3"], [24.0], 32768, "f16"), 3)
        # p2-concurrency-above-8: the engine has no fixed count of its own - past the old menu's 8, what the card
        # backs is offered (16 at 32K on this card), and one past that is still refused with the fitting number
        self.assertEqual(maya.ling_parallel(args(parallel=16), [], [24.0], 32768, "f16"), 16)
        with self.assertRaises(SystemExit):
            maya.ling_parallel(args(parallel=17), [], [24.0], 32768, "f16")
        with self.assertRaises(SystemExit):                    # (a number the card cannot back beside its experts)
            maya.ling_parallel(args(parallel=99), [], [24.0], 262144, "f16", None, 80.0)
        with self.assertRaises(SystemExit):                    # (two GPUs: the engine refuses --parallel on a split)
            maya.ling_parallel(args(parallel=2), [], [24.0, 24.0], 32768, "f16")
        _, cfg = self.write(args(parallel=2))                  # (a setup on one card writes the flag)
        self.assertEqual(cfg["args"][cfg["args"].index("--parallel") + 1], "2")
        _, solo = self.write(args())                           # (nothing asked: the flag stays off)
        self.assertNotIn("--parallel", solo["args"])

    def test_bench_knows_it(self):
        _, cfg = self.write(args())
        self.assertEqual(Path(maya.bench_exe(cfg)).name, maya.LING_EXE.name)
        self.assertEqual(maya.bench_model_name(cfg), "ling-3.2-air Ling-3.2-air-Maya-S")


if __name__ == "__main__":
    unittest.main()
