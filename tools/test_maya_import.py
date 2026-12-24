"""--import-model (#666): files downloaded some other way are found by size + sha256, whatever their names, and placed in
the models folder's layout.  Fake small files and a patched catalog; no GPU, no network.

With issue #3's runs too: --import-model with --model returns 0 so the setup continues in the same run and writes
the config; without one it ends non-zero with the exact command that sets the model up (a script's
--setup --import-model --yes --no-start used to exit 0 with no config written)."""
import argparse
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import saguaro as maya
import maya_import as MI


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


BIG = b"A" * 5000
BIG2 = b"B" * 7000
SMALL = b'{"a": 1}'
SHARED = b"GGUF" + b"v" * 2000
SHAPE = b"GGUF" + b"x" * 3000          # a GGUF whose size the table does not list


class ImportTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(MI, "SHARED_SMALL", 1000)     # (the fake files are small)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(MI, "MIN_UNLISTED", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models = self.root / "models"
        self.src = self.root / "downloads"
        self.src.mkdir()
        self.cat = [
            {"label": "Model-A", "rel": "Model-A/a-00001.safetensors", "size": len(BIG), "sha": [sha(BIG)]},
            {"label": "Model-A", "rel": "Model-A/a-00002.safetensors", "size": len(BIG2), "sha": [sha(BIG2)]},
            {"label": "Model-A", "rel": "Model-A/config.json", "size": len(SMALL), "sha": [sha(SMALL)]},
            {"label": "Model-B", "rel": "Model-B/shard-00001.gguf", "size": None, "sha": [sha(SHAPE)]},
            {"label": "Model-A", "rel": "Model-A/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
            {"label": "Model-B", "rel": "Model-B/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def put(self, rel, data):
        p = self.src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def run_import(self, copy=True, yes=True, model=None):
        code, warn, _ = self.run_import_out(copy=copy, yes=yes, model=model)
        return code, warn

    def run_import_out(self, copy=True, yes=True, model=None):
        a = argparse.Namespace(models_dir=str(self.models), copy=copy, yes=yes, model=model)
        with patch.object(maya, "import_catalog", return_value=self.cat), patch.object(maya, "configs", return_value=[]), \
                patch.object(maya, "say") as say, patch.object(maya, "ok"), patch.object(maya, "warn") as warn:
            code = maya.import_model(a, str(self.src))
        return code, warn, say

    def test_found_by_content_not_name_moved_and_recorded(self):
        a = self.put("xl/new folder/IMG_0001.bin", BIG)
        b = self.put("x2.tmp.zip", BIG2)
        self.put("any/cfg (1).json", SMALL)
        self.put("other/same-size-wrong.bin", b"C" * len(BIG))     # the right size, other bytes
        self.put("other/notes.txt", b"hello")
        code, _ = self.run_import(model="Model-A")                 # (a model named: the run goes on to the setup)
        self.assertEqual(code, 0)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertEqual((self.models / "Model-A/a-00002.safetensors").read_bytes(), BIG2)
        self.assertEqual((self.models / "Model-A/config.json").read_bytes(), SMALL)
        self.assertFalse(a.exists() or b.exists())                 # same drive: moved, not copied
        self.assertEqual((self.src / "other/same-size-wrong.bin").read_bytes(), b"C" * len(BIG))
        self.assertTrue((self.src / "other/notes.txt").exists())   # what did not match is untouched
        # recorded as verified: Saguaro's own check does not read the file again
        with patch.object(maya, "sha256_ok", side_effect=AssertionError("read again")), patch.object(maya, "say"):
            self.assertTrue(maya.sha256_checked(self.models / "Model-A/a-00001.safetensors", sha(BIG)))

    def test_unlisted_size_gguf_matched_by_hash_and_shared_file_follows_its_model(self):
        self.put("dl/1.part1", SHAPE)
        self.put("dl/2.dat", SHARED)
        self.run_import()
        self.assertEqual((self.models / "Model-B/shard-00001.gguf").read_bytes(), SHAPE)
        self.assertTrue((self.models / "Model-B/vision/mm.gguf").exists())    # B's file is there: B gets it
        self.assertFalse((self.models / "Model-A/vision/mm.gguf").exists())

    def test_shared_file_alone_is_not_guessed_into_a_model(self):
        self.put("dl/2.dat", SHARED)
        code, _ = self.run_import()
        self.assertFalse(self.models.exists() and any(self.models.rglob("mm.gguf")))
        self.assertTrue((self.src / "dl/2.dat").exists())

    def test_another_drive_is_copied_only_with_copy_and_the_original_stays(self):
        a = self.put("a.bin", BIG)
        with patch.object(MI, "same_drive", return_value=False):
            code, warn = self.run_import(copy=False)               # --yes, no --copy: nothing is copied
            self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())
            self.assertTrue(a.exists())
            self.assertTrue(any("--copy" in str(c) for c in warn.call_args_list))
            self.run_import(copy=True)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(a.exists())                                # the original is never deleted by a copy
        self.assertFalse(list(self.models.rglob("*.maya-import")))

    def test_existing_destination_is_not_replaced(self):
        dest = self.models / "Model-A/a-00001.safetensors"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"partial")
        a = self.put("a.bin", BIG)
        _, warn = self.run_import()
        self.assertEqual(dest.read_bytes(), b"partial")
        self.assertTrue(a.exists())
        self.assertTrue(warn.called)

    def test_a_hugging_face_cache_is_copied_and_left_whole(self):
        blob = self.put("hub/models--x--y/blobs/" + sha(BIG)[:20], BIG)
        snap = self.src / "hub/models--x--y/snapshots/abc/a-00001.safetensors"
        snap.parent.mkdir(parents=True)
        try:
            os.symlink(blob, snap)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        self.run_import()
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(blob.exists() and snap.is_symlink())       # the cache still works

    def test_report_names_what_is_missing(self):
        self.put("a.bin", BIG)
        got = MI.find(self.src, self.cat)
        placed, _ = MI.choose(got["found"])
        _, missing = MI.report_lines(self.cat, placed, self.models)
        self.assertEqual(missing, [("Model-A", ["a-00002.safetensors", "config.json", "mm.gguf"])])

    # issue #3: the import's own run must not end with no config written and exit 0

    def test_without_a_model_it_ends_non_zero_with_the_next_command(self):
        self.put("a.bin", BIG)
        code, _, say = self.run_import_out()                    # (the fake labels are no model's: the command's
        self.assertNotEqual(code, 0)                            #  model is a placeholder, the found ones listed)
        out = "\n".join(str(c) for c in say.call_args_list)
        self.assertIn("--setup --model <name>", out)
        self.assertIn("Model-A", out)

    def test_the_next_command_names_the_model_the_files_are_for(self):
        self.cat = [{"label": "Qwen3.8-Flash-Next-Q8_0", "rel": "Qwen3.8-Flash-Next-Q8_0/m.gguf",
                     "size": len(BIG), "sha": [sha(BIG)]}]
        self.put("a.bin", BIG)
        code, _, say = self.run_import_out()
        self.assertNotEqual(code, 0)
        out = "\n".join(str(c) for c in say.call_args_list)
        self.assertIn(f"Next: {maya.ME} --setup --model Qwen3.8-Flash-Next-Q8_0", out)

    def test_with_a_model_it_returns_zero_and_the_setup_continues(self):
        self.put("a.bin", BIG)
        code, _, say = self.run_import_out(model="Model-A")
        self.assertEqual(code, 0)
        self.assertTrue((self.models / "Model-A/a-00001.safetensors").exists())
        out = "\n".join(str(c) for c in say.call_args_list)
        self.assertIn("setting up Model-A in this same run", out)
        self.assertNotIn("Next:", out)

    def test_another_drive_without_copy_places_nothing_and_ends_non_zero(self):
        self.put("a.bin", BIG)
        with patch.object(MI, "same_drive", return_value=False):
            code, _, say = self.run_import_out(copy=False)      # (--yes: the copy question takes its default, no)
        self.assertNotEqual(code, 0)
        out = "\n".join(str(c) for c in say.call_args_list)
        self.assertIn("Nothing was placed", out)
        self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())


class LabelModelTests(unittest.TestCase):
    """import_label_model: the --model value a found file's catalog label names (the next command's model)."""

    def test_qwen4_folder_labels_name_their_quant(self):
        self.assertEqual(maya.import_label_model("Qwen4-35B-A3B/UD-Q6_K"), "qwen4-35b-a3b-ud-q6_k")
        self.assertEqual(maya.import_label_model("Qwen4-35B-A3B/UD-Q4_K_XL"), "qwen4-35b-a3b")   # (the default)
        self.assertEqual(maya.import_label_model("Qwen4-35B-A3B"), "qwen4-35b-a3b-q8_0")         # (folderless)

    def test_labels_that_are_model_names_themselves(self):
        self.assertEqual(maya.import_label_model("Qwen3.8-Flash-Next-Q8_0"), "Qwen3.8-Flash-Next-Q8_0")
        self.assertEqual(maya.import_label_model("Maya-S24"), "Maya-S24")
        self.assertEqual(maya.import_label_model("Inkling-2-Mini"), "Inkling-2-Mini")
        self.assertEqual(maya.import_label_model("Hy4-Flash-Maya-S"), "Hy4-Flash-Maya-S")

    def test_a_subfolder_names_the_model_it_sits_under(self):
        self.assertEqual(maya.import_label_model("Maya-S24/vision"), "Maya-S24")
        self.assertEqual(maya.import_label_model("Qwen4-35B-A3B/MTP"), "Qwen4-35B-A3B")

    def test_a_label_that_names_no_model(self):
        self.assertIsNone(maya.import_label_model("Qwen3.8-Flash-Next-MTP-Lamina"))   # (the draft layer alone)
        self.assertIsNone(maya.import_label_model("Model-A"))                         # (not a Saguaro model)


class MainImportTests(unittest.TestCase):
    """issue #3's two runs through main(): --import-model with --model sets the model up in the same run (the config
    is written, exit 0 with --no-start); without one the run ends non-zero before the setup, with the command that
    does.  set_up, the catalog and the config list are faked; no GPU, no network."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = self.root / "downloads"
        self.src.mkdir()
        (self.src / "a.bin").write_bytes(BIG)
        self.models = self.root / "models"
        self.cat = [{"label": "Qwen3.8-Flash-Next-Q8_0",
                     "rel": "Qwen3.8-Flash-Next-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00001.gguf",
                     "size": len(BIG), "sha": [sha(BIG)]}]
        self.set_up_calls = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, *extra):
        argv = ["--setup", "--import-model", str(self.src), "--models-dir", str(self.models),
                "--backend", "cuda", "--yes", "--no-start", *extra]

        def fake_set_up(a, prev):
            self.set_up_calls.append((a.model, getattr(a, "qfn_quant", None)))
            return self.root / "saguaro-x.json"

        out = io.StringIO()
        with patch.object(sys, "argv", ["saguaro.py", *argv]), \
                patch.dict(os.environ, {"SAGUARO_SH": "1"}), \
                patch.object(maya, "import_catalog", return_value=self.cat), \
                patch.object(maya, "configs", return_value=[]), \
                patch.object(maya, "migrate_config_names", return_value=[]), \
                patch.object(maya, "set_up", side_effect=fake_set_up), \
                patch.object(maya, "setup_screen", return_value=False), \
                patch.object(sys, "stdout", new=out):
            code = maya.main()
        return code, out.getvalue()

    def test_import_with_a_model_sets_up_in_the_same_run(self):
        code, out = self.run_main("--model", "qwen3.8-flash-next-q8_0")
        self.assertEqual(code, 0)
        self.assertEqual(self.set_up_calls, [(maya.QFN, "q8_0")])       # (the setup ran, with the model and quant)
        self.assertTrue((self.models / self.cat[0]["rel"]).exists())    # (the files are in place for it)

    def test_import_without_a_model_ends_non_zero_before_the_setup(self):
        code, out = self.run_main()
        self.assertNotEqual(code, 0)
        self.assertEqual(self.set_up_calls, [])
        self.assertIn(f"Next: {maya.ME} --setup --model Qwen3.8-Flash-Next-Q8_0", out)


if __name__ == "__main__":
    unittest.main()
