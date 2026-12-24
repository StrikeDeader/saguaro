"""tools/test_setup_data_folder.py - the data folder beside the project (where the downloads go by default): the
first of saguaro-data / Saguaro-data / Maya-data that exists is used, else saguaro-data (a new install creates it).
The one rule is tools/data_folders.py - saguaro.py's default_models_dir / models_folder, the Models page and
qwen4_dayone all read it through there.  An existing folder is never renamed, moved or removed; a config's explicit
models_dir (or --models-dir) always wins; and when more than one data folder exists the setup says which one it is
and that the others are not.  No GPU, no network.

    python -m unittest tools.test_setup_data_folder -v
"""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import data_folders as DF  # noqa: E402


def _case_sensitive() -> bool:
    """The temp disk keeps `saguaro-data` and `Saguaro-data` apart (macOS's and Windows' own disks do not)."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a").mkdir()
        return not (Path(d) / "A").exists()


TWO_NAMES = unittest.skipUnless(_case_sensitive(), "a case-insensitive disk: saguaro-data and Saguaro-data are one folder")


class DataFolder(unittest.TestCase):
    """default_models_dir / data_folder_note / models_folder resolve the data folder the one way (data_folders)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        self.root = self.d / "saguaro"
        self.root.mkdir()
        p = patch.object(maya, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)

    def folder(self, name):
        (self.d / name).mkdir()
        return self.d / name

    # --- the resolution order (a fresh install, and the earlier folders kept working as they are) ---
    def test_fresh_install_uses_saguaro_data(self):
        self.assertEqual(maya.default_models_dir(), self.d / "saguaro-data" / "models")
        self.assertEqual(DF.data_dir(self.root), self.d / "saguaro-data")

    def test_only_saguaro_data_is_used_unchanged(self):
        self.folder("Saguaro-data")
        self.assertEqual(maya.default_models_dir(), self.d / "Saguaro-data" / "models")
        self.assertTrue((self.d / "Saguaro-data").is_dir())       # (used as it is: not renamed, not moved)

    def test_only_maya_data_is_used(self):
        self.folder("Maya-data")
        self.assertEqual(maya.default_models_dir(), self.d / "Maya-data" / "models")

    @TWO_NAMES
    def test_saguaro_data_wins_over_saguaro_data_and_says_so(self):
        self.folder("Saguaro-data")
        self.folder("saguaro-data")
        self.assertEqual(maya.default_models_dir(), self.d / "saguaro-data" / "models")
        note = maya.data_folder_note()
        self.assertIn("saguaro-data/ is used", note)
        self.assertIn("Saguaro-data", note)
        self.assertIn("not used", note)
        self.assertTrue((self.d / "Saguaro-data").is_dir())       # (the other is left as it is)

    @TWO_NAMES
    def test_note_when_all_three_exist(self):
        for name in ("Maya-data", "Saguaro-data", "saguaro-data"):
            self.folder(name)
        note = maya.data_folder_note()
        self.assertIn("saguaro-data/ is used", note)
        self.assertIn("Saguaro-data and Maya-data", note)

    def test_no_note_with_at_most_one_folder(self):
        self.assertIsNone(maya.data_folder_note())                # (fresh: none exist)
        self.folder("Saguaro-data")
        self.assertIsNone(maya.data_folder_note())                # (only one: nothing to clarify)

    # --- a config's explicit models_dir / --models-dir always wins (never rewritten) ---
    @TWO_NAMES
    def test_explicit_models_dir_wins(self):
        self.folder("Saguaro-data")
        self.folder("saguaro-data")
        explicit = self.d / "my-models"
        said = []
        with patch.object(maya, "say", lambda msg="": said.append(msg)):
            got = maya.models_folder(SimpleNamespace(models_dir=str(explicit)), {})
        self.assertEqual(got, explicit.resolve())
        self.assertEqual(said, [])                                # (the user chose: no note about the data folders)

    @TWO_NAMES
    def test_existing_config_models_dir_is_kept_on_update(self):
        self.folder("Saguaro-data")
        self.folder("saguaro-data")
        cfg = self.d / "cfg-models"
        said = []
        with patch.object(maya, "say", lambda msg="": said.append(msg)):
            got = maya.models_folder(SimpleNamespace(models_dir=None), {"models_dir": str(cfg)})
        self.assertEqual(got, cfg)
        self.assertEqual(said, [])                                # (the config's folder is kept, not the default)

    def test_config_data_dir_is_kept(self):
        # (a config from before --models-dir has its data_dir, whose models/ held the downloads)
        self.folder("saguaro-data")
        dd = self.d / "old-data"
        got = maya.models_folder(SimpleNamespace(models_dir=None), {"data_dir": str(dd)})
        self.assertEqual(got, dd / "models")

    # --- the default branch says which folder is used (the plan's "saguaro-data + Saguaro-data -> saguaro-data with the note") ---
    @TWO_NAMES
    def test_default_branch_prints_the_note(self):
        self.folder("Saguaro-data")
        self.folder("saguaro-data")
        said = []
        with patch.object(maya, "say", lambda msg="": said.append(msg)):
            got = maya.models_folder(SimpleNamespace(models_dir=None), {})
        self.assertEqual(got, self.d / "saguaro-data" / "models")
        self.assertTrue(any("saguaro-data/ is used" in s for s in said), said)


class DataFoldersModule(unittest.TestCase):
    """data_folders itself: the FOLDERS order and data_dir / models_dir / existing."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name).resolve()
        self.root = self.d / "saguaro"
        self.root.mkdir()

    def test_fold_order(self):
        self.assertEqual(DF.FOLDERS, ("saguaro-data", "Saguaro-data", "Maya-data"))

    @TWO_NAMES
    def test_existing_in_order(self):
        for name in ("Maya-data", "Saguaro-data", "saguaro-data"):
            (self.d / name).mkdir()
        self.assertEqual([p.name for p in DF.existing(self.root)],
                         ["saguaro-data", "Saguaro-data", "Maya-data"])

    def test_existing_empty_on_fresh(self):
        self.assertEqual(DF.existing(self.root), [])

    def test_models_dir_is_data_dir_plus_models(self):
        (self.d / "Saguaro-data").mkdir()
        self.assertEqual(DF.models_dir(self.root), self.d / "Saguaro-data" / "models")


if __name__ == "__main__":
    unittest.main()