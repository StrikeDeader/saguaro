"""tools/test_setup_find_models.py - issue #4: a setup again finds the models outside the default folder.  Before
offering a download, config_model_dirs / find_model_on_disk look where the existing configs' model paths point
(installer.models_dir and the model paths in every saguaro-<model>.json / the older maya-<model>.json) and the earlier
default data folders' models/ (Saguaro-data, Maya-data), so qwen4_files_step uses the files in place and says where,
instead of offering the download until --models-dir.  No GPU, no network, temp dirs only.

    python -m unittest tools.test_setup_find_models -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
from families import qwen4 as F  # noqa: E402


def _case_sensitive() -> bool:
    """The temp disk keeps `saguaro-data` and `Saguaro-data` apart (macOS's and Windows' own disks do not)."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a").mkdir()
        return not (Path(d) / "A").exists()


TWO_NAMES = unittest.skipUnless(_case_sensitive(), "a case-insensitive disk: saguaro-data and Saguaro-data are one folder")


class FindModelsBase(unittest.TestCase):
    """A temp project folder (maya.ROOT) beside a temp data area; nothing touches the real checkout."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "saguaro"
        self.root.mkdir()
        p = mock.patch.object(maya, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def write_config(self, name, installer):
        # ("exe": the 1.3.6 list rule - a json carrying neither the engine ("exe") nor its arguments ("args") is no
        # config (config_names.list_configs); a real setup always writes the exe, so the fixtures carry one too)
        (self.root / name).write_text(json.dumps({"exe": str(self.root / "saguaro-engine"), "installer": installer}),
                                      encoding="utf-8")

    def make_model_files(self, folder, names, sizes=None):
        """`sizes` (name -> published bytes) writes each file at its published size (sparse), i.e. whole; without it
        the files are 1 byte - a truncated copy, which the search must not take."""
        folder.mkdir(parents=True, exist_ok=True)
        for n in names:
            p = folder / n
            if sizes is not None:
                with open(p, "wb") as f:
                    f.truncate(sizes[n])
            else:
                p.write_bytes(b"x")
        return folder


class ConfigModelDirs(FindModelsBase):
    """config_model_dirs: the folders the existing configs' model paths point at, then the data folders' models/."""

    def test_models_dir_of_a_config(self):
        other = self.base / "opt-models"
        other.mkdir()
        self.write_config("saguaro-qwen4-35b-a3b-q8_0.json", {"models_dir": str(other)})
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        self.assertIn(other, maya.config_model_dirs(models))

    def test_earlier_maya_config_is_read_too(self):
        other = self.base / "old"
        other.mkdir()
        self.write_config("maya-qwen4.json", {"models_dir": str(other)})
        models = self.base / "m"
        models.mkdir()
        self.assertIn(other, maya.config_model_dirs(models))

    def test_data_dir_models_and_files_dir(self):
        dd = self.base / "olddata"
        (dd / "models").mkdir(parents=True)
        fd = self.base / "files"
        fd.mkdir()
        self.write_config("saguaro-x.json", {"data_dir": str(dd), "files_dir": str(fd)})
        models = self.base / "m"
        models.mkdir()
        got = maya.config_model_dirs(models)
        self.assertIn(dd / "models", got)
        self.assertIn(fd, got)

    def test_gguf_file_folder_and_gguf_dir(self):
        gg = self.base / "gg"
        gg.mkdir()
        (gg / "model.gguf").write_bytes(b"x")
        gd = self.base / "ggd"
        gd.mkdir()
        self.write_config("saguaro-x.json", {"gguf": str(gg / "model.gguf"), "gguf_dir": str(gd)})
        models = self.base / "m"
        models.mkdir()
        got = maya.config_model_dirs(models)
        self.assertIn(gg, got)                       # (the gguf file's own folder)
        self.assertIn(gd, got)

    @TWO_NAMES
    def test_earlier_default_data_folders_and_models_left_out(self):
        (self.base / "Saguaro-data" / "models").mkdir(parents=True)
        (self.base / "Maya-data" / "models").mkdir(parents=True)
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        got = maya.config_model_dirs(models)
        self.assertIn(self.base / "Saguaro-data" / "models", got)
        self.assertIn(self.base / "Maya-data" / "models", got)
        self.assertNotIn(models, got)                # (the folder this setup resolved is left out)

    def test_models_itself_left_out_and_deduped(self):
        models = self.base / "saguaro-data" / "models"
        models.mkdir(parents=True)
        self.write_config("saguaro-a.json", {"models_dir": str(models)})
        self.write_config("saguaro-b.json", {"models_dir": str(models)})
        self.assertEqual(maya.config_model_dirs(models), [])

    def test_missing_dirs_skipped(self):
        self.write_config("saguaro-x.json", {"models_dir": str(self.base / "nope")})
        models = self.base / "m"
        models.mkdir()
        self.assertEqual(maya.config_model_dirs(models), [])


class FindModelOnDisk(FindModelsBase):
    """find_model_on_disk: each root as a models folder (root / rel) and as the folder holding the files (root)."""

    def test_finds_under_a_models_folder(self):
        r = self.base / "opt"
        sub = r / "Model" / "QUANT"
        self.make_model_files(sub, ["a.gguf", "b.gguf"])
        self.assertEqual(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]), sub)

    def test_finds_directly_in_a_folder(self):
        r = self.base / "files"
        self.make_model_files(r, ["a.gguf", "b.gguf"])
        self.assertEqual(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]), r)

    def test_a_folder_missing_a_file_is_not_taken(self):
        r = self.base / "opt"
        self.make_model_files(r / "Model" / "QUANT", ["a.gguf"])        # (only one of the two)
        self.assertIsNone(maya.find_model_on_disk([r], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]))

    def test_first_root_that_holds_all_wins(self):
        r1, r2 = self.base / "one", self.base / "two"
        self.make_model_files(r2 / "Model" / "QUANT", ["a.gguf", "b.gguf"])
        self.make_model_files(r1 / "Model" / "QUANT", ["a.gguf"])       # (one short, then the whole in r2)
        self.assertEqual(maya.find_model_on_disk([r1, r2], Path("Model") / "QUANT", ["a.gguf", "b.gguf"]),
                         r2 / "Model" / "QUANT")

    def test_a_truncated_folder_is_skipped_when_whole_is_asked(self):
        """(review M2) with `whole`, a folder whose files are present but truncated is not taken: the search moves on
        to the next root, so a partial copy neither is used nor shadows a whole one."""
        r1, r2 = self.base / "one", self.base / "two"
        self.make_model_files(r1 / "Model" / "QUANT", ["a.gguf", "b.gguf"])               # (1 byte: truncated)
        self.make_model_files(r2 / "Model" / "QUANT", ["a.gguf", "b.gguf"],
                              sizes={"a.gguf": 9, "b.gguf": 9})                           # (whole)
        self.assertEqual(maya.find_model_on_disk([r1, r2], Path("Model") / "QUANT", ["a.gguf", "b.gguf"],
                                                 whole=lambda p: p.stat().st_size >= 9),
                         r2 / "Model" / "QUANT")
        self.assertIsNone(maya.find_model_on_disk([r1], Path("Model") / "QUANT", ["a.gguf", "b.gguf"],
                                                  whole=lambda p: p.stat().st_size >= 9))


class Qwen4UsesModelsOutsideDefault(FindModelsBase):
    """issue #4's own case: the quant's files are in a folder an existing config names, outside this setup's models
    folder - qwen4_files_step uses them and says where, with no download offered."""

    M, Q = "35b-a3b", "ud-iq2_xxs"

    def names(self):
        return list(F.model(self.M)["quants"][self.Q]["files"])

    def sizes(self):
        return {n: v[0] for n, v in F.model(self.M)["quants"][self.Q]["files"].items()}

    def sub_folder(self, models_root):
        return models_root / F.model(self.M)["name"] / F.model(self.M)["quants"][self.Q]["folder"]

    def test_found_in_a_config_models_dir_no_download(self):
        other = self.base / "opt-models" / "saguaro"
        sub = self.sub_folder(other)
        self.make_model_files(sub, self.names(), sizes=self.sizes())     # (whole: the published size)
        self.write_config("saguaro-qwen4-35b-a3b-ud-iq2_xxs.json", {"models_dir": str(other)})
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        said = []
        with mock.patch.object(maya, "ok", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "say", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "qwen4_download", side_effect=AssertionError("must not offer a download")):
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        self.assertEqual([f.name for f in got], self.names())
        self.assertEqual(got[0].parent, sub)
        self.assertTrue(any(str(sub) in s for s in said), said)        # (it says where it found them)

    def test_not_found_elsewhere_still_offers_the_download(self):
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=None) as dl:
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        dl.assert_called_once()
        self.assertIsNone(got)

    def test_a_truncated_copy_in_a_config_folder_is_not_used(self):
        """(review M2) an interrupted download left in a config-named folder is not whole: the search skips it and
        the download is offered, as before the search - not a copy that would only fail at engine load."""
        other = self.base / "opt-models" / "saguaro"
        sub = self.sub_folder(other)
        self.make_model_files(sub, self.names())                        # (1 byte: truncated, not the published size)
        self.write_config("saguaro-qwen4-35b-a3b-ud-iq2_xxs.json", {"models_dir": str(other)})
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=None) as dl:
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        dl.assert_called_once()                                         # (the truncated copy is skipped, download offered)
        self.assertIsNone(got)

    def test_a_whole_copy_in_a_config_folder_does_not_shadow_a_whole_default_one(self):
        """(review M2) the scan runs only when this setup's own copy is not whole: a whole copy in the default folder
        is used (qwen4_download, sha256-checked) and a copy a config names elsewhere is never preferred over it."""
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        src = d / F.model(self.M)["quants"][self.Q]["folder"]
        self.make_model_files(src, self.names(), sizes=self.sizes())    # (whole in the default folder)
        other = self.base / "opt-models" / "saguaro"
        self.make_model_files(self.sub_folder(other), self.names())     # (a copy a config names elsewhere)
        self.write_config("saguaro-qwen4-35b-a3b-ud-iq2_xxs.json", {"models_dir": str(other)})
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=[src / n for n in self.names()]) as dl:
            got = maya.qwen4_files_step(SimpleNamespace(gguf_dir=None), d, self.M, self.Q)
        dl.assert_called_once()
        self.assertEqual(dl.call_args[0][1], src)                       # (the default folder, not the config-named copy)
        self.assertEqual(got[0].parent, src)


class Qwen4PartFiles(FindModelsBase):
    """(review M1) the download's parts - the MTP drafter (the issue's own 51 GB counts its 2 GB), the picture tower,
    the DMTP drafter - go through the same search: qwen4_part_files uses the part's files where the configs point and
    says where, with no download offered; not found, qwen4_download offers it into the part's folder as before."""

    M = "35b-a3b"

    def ent(self, part):
        return maya.qwen4_entry(self.M, part)

    def test_mtp_found_in_a_config_folder_no_download(self):
        ent = self.ent("mtp")
        other = self.base / "opt-models" / "saguaro"
        sub = other / F.model(self.M)["name"] / ent["folder"]
        self.make_model_files(sub, list(ent["files"]), sizes={n: v for n, v in ent["files"].items()})
        self.write_config("saguaro-qwen4-35b-a3b-q8_0.json", {"models_dir": str(other)})
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        said = []
        with mock.patch.object(maya, "ok", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "say", side_effect=lambda *a: said.append(" ".join(map(str, a)))), \
                mock.patch.object(maya, "qwen4_download", side_effect=AssertionError("must not offer a download")):
            got = maya.qwen4_part_files(SimpleNamespace(gguf_dir=None), d, ent, "MTP drafter")
        self.assertEqual([f.name for f in got], list(ent["files"]))
        self.assertEqual(got[0].parent, sub)
        self.assertTrue(any(str(sub) in s for s in said), said)        # (it says where it found them)

    def test_mtp_not_found_offers_the_download_into_its_folder(self):
        ent = self.ent("mtp")
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=None) as dl:
            got = maya.qwen4_part_files(SimpleNamespace(gguf_dir=None), d, ent, "MTP drafter")
        dl.assert_called_once()
        self.assertEqual(dl.call_args[0][1], d / ent["folder"])        # (the MTP folder under the model folder)
        self.assertIsNone(got)

    def test_a_truncated_mtp_copy_is_not_used(self):
        ent = self.ent("mtp")
        other = self.base / "opt-models" / "saguaro"
        sub = other / F.model(self.M)["name"] / ent["folder"]
        self.make_model_files(sub, list(ent["files"]))                 # (1 byte: truncated)
        self.write_config("saguaro-qwen4-35b-a3b-q8_0.json", {"models_dir": str(other)})
        d = (self.base / "saguaro-data" / "models") / F.model(self.M)["name"]
        with mock.patch.object(maya, "ok"), mock.patch.object(maya, "say"), \
                mock.patch.object(maya, "qwen4_download", return_value=None) as dl:
            got = maya.qwen4_part_files(SimpleNamespace(gguf_dir=None), d, ent, "MTP drafter")
        dl.assert_called_once()
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()