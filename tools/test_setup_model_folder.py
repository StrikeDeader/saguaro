"""tools/test_setup_model_folder.py - the setup's default model folder looks for the model before it offers a
download (the beta.8 Mac gate: <models>/Inkling-2-Mini-UD-Q4_K_XL already held the GGUF, while a stock
`--setup --model ik2` offered an 18 GB download into an empty <models>/Inkling-2-Mini).  existing_model_folder is the
one rule - the real name (<model>-<quant>) first, then the bare <model> - and ik2_dir / qfn_dir / qwen4_dir / hy4_dir /
ling_dir pick through it; qwen4_files_step reads a quant's files flat in the model folder as well.  Temp dirs only:
no GPU, no network, no engine.

    python -m unittest tools.test_setup_model_folder -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from families import qwen4 as F  # noqa: E402


def args(**kw):
    base = dict(model_dir=None, gguf_dir=None, no_vision=False)
    base.update(kw)
    return SimpleNamespace(**base)


class FolderBase(unittest.TestCase):
    """A temp models folder; the setup's chatter is silenced (the picks say nothing of their own)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.models = self.root / "saguaro-data" / "models"
        self.models.mkdir(parents=True)
        for name in ("ok", "say", "step", "warn"):
            p = patch.object(maya, name, lambda *a, **kw: None)
            p.start()
            self.addCleanup(p.stop)

    def put(self, folder, names, size=1):
        """A folder under the models folder holding `names` (1 byte each: a copy that is there, not necessarily whole)."""
        d = self.models / folder
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            p = d / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * size)
        return d


class ExistingModelFolder(FolderBase):
    """The rule itself: the first folder under the models folder that holds every file, in the order given."""

    FILES = ["model-QUANT.gguf", "tokenizer.json"]

    def test_the_real_name_folder_is_taken(self):
        d = self.put("Model-QUANT", self.FILES)
        self.assertEqual(maya.existing_model_folder(self.models, ["Model-QUANT", "Model"], self.FILES), d)

    def test_the_bare_model_folder_is_taken_when_the_real_name_is_absent(self):
        d = self.put("Model", self.FILES)
        self.assertEqual(maya.existing_model_folder(self.models, ["Model-QUANT", "Model"], self.FILES), d)

    def test_the_first_of_the_two_is_taken(self):
        self.put("Model-QUANT", self.FILES)
        self.put("Model", self.FILES)
        self.assertEqual(maya.existing_model_folder(self.models, ["Model-QUANT", "Model"], self.FILES),
                         self.models / "Model-QUANT")

    def test_a_folder_missing_a_file_is_not_taken(self):
        self.put("Model-QUANT", self.FILES[:1])                     # (one of the two)
        self.put("Model", ["unrelated.txt"])
        self.assertIsNone(maya.existing_model_folder(self.models, ["Model-QUANT", "Model"], self.FILES))

    def test_a_folder_of_a_other_model_is_not_taken(self):
        self.put("Model-QUANT", ["other-model-QUANT.gguf"])
        self.assertIsNone(maya.existing_model_folder(self.models, ["Model-QUANT"], self.FILES))

    def test_a_truncated_folder_is_skipped_when_whole_is_asked(self):
        """(the same rule as find_model_on_disk's `whole`) a half-downloaded copy is neither used nor allowed to
        shadow a whole one: the search moves on, and the download stands when nothing else is whole."""
        small = self.put("Model", self.FILES)                       # (1 byte: truncated)
        whole = self.put("Model-QUANT", self.FILES, size=8)
        got = maya.existing_model_folder(self.models, ["Model", "Model-QUANT"], self.FILES,
                                         whole=lambda p: p.stat().st_size >= 8)
        self.assertEqual(got, whole)
        self.assertIsNone(maya.existing_model_folder(self.models, ["Model"], self.FILES,
                                                     whole=lambda p: p.stat().st_size >= 8))
        self.assertTrue(small.is_dir())

    def test_an_absolute_folder_is_taken_as_it_is(self):
        d = self.root / "somewhere" / "else"
        d.mkdir(parents=True)
        (d / self.FILES[0]).write_bytes(b"x")
        (d / self.FILES[1]).write_bytes(b"x")
        self.assertEqual(maya.existing_model_folder(self.models, [str(d)], self.FILES), d)

    def test_an_empty_models_folder_finds_nothing(self):
        self.assertIsNone(maya.existing_model_folder(self.models, ["Model-QUANT", "Model"], self.FILES))

    def test_a_file_named_like_the_folder_is_not_a_folder(self):
        (self.models / "Model-QUANT").write_bytes(b"x")
        self.assertIsNone(maya.existing_model_folder(self.models, ["Model-QUANT"], self.FILES))


class Ik2DefaultFolder(FolderBase):
    """The reported case: the Mac's <models>/Inkling-2-Mini-UD-Q4_K_XL holds the GGUF, so the setup uses it instead of
    offering 18 GB into an empty <models>/Inkling-2-Mini."""

    GGUF = "Inkling-2-Mini-UD-Q4_K_XL.gguf"

    def test_the_real_name_folder_is_used(self):
        d = self.put(f"{maya.IK2}-UD-Q4_K_XL", [self.GGUF])
        self.assertEqual(maya.ik2_dir(args(), self.models, {}, Q.IK2_QUANT), d)

    def test_the_bare_folder_is_used_and_is_the_default_too(self):
        d = self.put(maya.IK2, [self.GGUF])
        self.assertEqual(maya.ik2_dir(args(), self.models, {}, Q.IK2_QUANT), d)

    def test_an_empty_models_folder_keeps_the_default(self):
        self.assertEqual(maya.ik2_dir(args(), self.models, {}, Q.IK2_QUANT), self.models / maya.IK2)

    def test_a_folder_holding_only_part_of_it_is_not_used(self):
        self.put(f"{maya.IK2}-UD-Q4_K_XL", ["mmproj-Inkling-2-Mini-BF16.gguf"])   # (the vision tower, not the model)
        self.assertEqual(maya.ik2_dir(args(), self.models, {}, Q.IK2_QUANT), self.models / maya.IK2)

    def test_model_dir_still_wins(self):
        d = self.put(f"{maya.IK2}-UD-Q4_K_XL", [self.GGUF])
        self.assertEqual(maya.ik2_dir(args(model_dir=str(self.root / "mine")), self.models, {}, Q.IK2_QUANT),
                         self.root / "mine")

    def test_the_folder_of_the_setup_before_still_wins(self):
        d = self.root / "the-9070-xt-card"
        d.mkdir()
        (d / self.GGUF).write_bytes(b"GGUF")
        prev = {"installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT, "model_dir": str(d)}}
        self.put(f"{maya.IK2}-UD-Q4_K_XL", [self.GGUF])
        self.assertEqual(maya.ik2_dir(args(), self.models, prev, Q.IK2_QUANT), d)

    def test_the_model_step_finds_it_there_with_no_download(self):
        """The whole point: with the folder picked, step 5 reads the file where it is - offer_download is never
        reached."""
        d = self.put(f"{maya.IK2}-UD-Q4_K_XL", [self.GGUF])
        got = maya.ik2_dir(args(), self.models, {}, Q.IK2_QUANT)
        with patch.object(maya, "file_incomplete", lambda *x: None), \
                patch.object(maya, "sha256_checked", lambda *x: True), \
                patch.object(maya, "rotational", lambda p: False), \
                patch.object(maya, "offer_download", side_effect=AssertionError("a download must not be offered")):
            self.assertEqual(maya.ik2_model_step(args(), got), got / self.GGUF)


class QfnDefaultFolder(FolderBase):
    """Qwen3.8-Flash-Next: the download's own name (<model>-<quant>) or a folder here that already holds the shards."""

    QUANT = "ud-q4_k_xl"

    def names(self):
        return list(maya.qfn_entry(self.QUANT)["files"])

    def test_a_folder_holding_the_shards_is_used(self):
        d = self.put(maya.QFN, self.names())                      # (the bare model's folder)
        self.assertEqual(maya.qfn_dir(args(), self.models, self.QUANT), d)

    def test_the_real_name_folder_is_used(self):
        d = self.put(maya.qfn_entry(self.QUANT)["name"], self.names())
        self.assertEqual(maya.qfn_dir(args(), self.models, self.QUANT), d)

    def test_an_empty_models_folder_keeps_the_default(self):
        self.assertEqual(maya.qfn_dir(args(), self.models, self.QUANT),
                         self.models / maya.qfn_entry(self.QUANT)["name"])

    def test_a_folder_holding_only_one_shard_is_not_used(self):
        self.put(maya.qfn_entry(self.QUANT)["name"], self.names()[:1])
        self.assertEqual(maya.qfn_dir(args(), self.models, self.QUANT),
                         self.models / maya.qfn_entry(self.QUANT)["name"])


class Qwen4DefaultFolder(FolderBase):
    """Qwen4: <models>/<model name>/<quant folder> by default; a folder here that already holds the quant's files -
    the real name flat, or the bare <model name> - is used instead, and qwen4_files_step reads them there."""

    M, QUANT = "35b-a3b", "ud-iq2_xxs"

    def names(self):
        return list(F.model(self.M)["quants"][self.QUANT]["files"])

    def test_the_flat_real_name_folder_is_used(self):
        d = self.put(f'{F.model(self.M)["name"]}-UD-IQ2_XXS', self.names())
        self.assertEqual(maya.qwen4_dir(args(), self.models, self.M, self.QUANT), d)

    def test_an_empty_models_folder_keeps_the_default(self):
        self.assertEqual(maya.qwen4_dir(args(), self.models, self.M, self.QUANT), self.models / F.model(self.M)["name"])

    def test_the_quant_folder_inside_the_default_is_left_to_the_step(self):
        """(the layout the setup downloads into: nothing flat here, so the default stands and qwen4_files_step looks
        in <model folder>/<quant folder> as before.)"""
        d = maya.qwen4_dir(args(), self.models, self.M, self.QUANT)
        self.assertEqual(d, self.models / F.model(self.M)["name"])

    def test_files_flat_in_the_model_folder_are_used_with_no_download(self):
        d = self.put(f'{F.model(self.M)["name"]}-UD-IQ2_XXS', self.names())
        with patch.object(maya, "file_incomplete", lambda *x: None), \
                patch.object(maya, "sha256_checked", lambda *x: True), \
                patch.object(maya, "offer_download", side_effect=AssertionError("a download must not be offered")), \
                patch.object(maya, "config_model_dirs", lambda *x: []):
            got = maya.qwen4_files_step(args(), d, self.M, self.QUANT)
        self.assertEqual([f.name for f in got], self.names())
        self.assertEqual(got[0].parent, d)                      # (read where they are: flat in the model folder)

    def test_a_truncated_flat_copy_is_offered_the_download(self):
        """A copy that is there but not whole (file_incomplete says so) is not used: the download stands, as before."""
        d = self.put(f'{F.model(self.M)["name"]}-UD-IQ2_XXS', self.names())
        with patch.object(maya, "file_incomplete", lambda m, p: "truncated"), \
                patch.object(maya, "qwen4_download", return_value=None) as dl, \
                patch.object(maya, "config_model_dirs", lambda *x: []):
            got = maya.qwen4_files_step(args(), d, self.M, self.QUANT)
        dl.assert_called_once()
        self.assertEqual(dl.call_args[0][1], d)                 # (into the folder that holds them, not a fresh one)
        self.assertIsNone(got)

    def test_the_default_quant_folder_is_still_used_when_it_is_there(self):
        d = self.models / F.model(self.M)["name"]
        sub = self.put(F.model(self.M)["name"], [f'UD-IQ2_XXS/{n}' for n in self.names()])
        with patch.object(maya, "file_incomplete", lambda *x: None), \
                patch.object(maya, "sha256_checked", lambda *x: True), \
                patch.object(maya, "qwen4_download", return_value=[sub / "UD-IQ2_XXS" / n for n in self.names()]) as dl:
            got = maya.qwen4_files_step(args(), d, self.M, self.QUANT)
        self.assertEqual(dl.call_args[0][1], sub / "UD-IQ2_XXS")   # (the quant folder inside, as before)
        self.assertEqual(got[0].parent, sub / "UD-IQ2_XXS")


class Hy4DefaultFolder(FolderBase):
    """Hy4-Flash: a folder here laid out as the repo has it (<models>/Hy4-Flash/Maya-S/...) is used; the size's own
    folder stays the default."""

    QUANT = "maya-s"

    def rels(self, vision=True):
        m = maya.hy4_entry(self.QUANT, vision=vision)
        return [m["rel"][m[r]] for r in ("trunk", "ngram", "mmproj") if m.get(r)]

    def test_the_repo_layout_under_the_bare_model_is_used(self):
        d = self.put(maya.HY4, self.rels())
        self.assertEqual(maya.hy4_dir(args(), self.models, {}, self.QUANT), d)

    def test_an_empty_models_folder_keeps_the_default(self):
        self.assertEqual(maya.hy4_dir(args(), self.models, {}, self.QUANT), self.models / maya.HY4_QUANTS[self.QUANT])

    def test_a_size_folder_holding_only_the_trunk_is_not_used(self):
        m = maya.hy4_entry(self.QUANT, vision=False)
        self.put(maya.HY4_QUANTS[self.QUANT], [m["rel"][m["trunk"]]])
        self.assertEqual(maya.hy4_dir(args(), self.models, {}, self.QUANT), self.models / maya.HY4_QUANTS[self.QUANT])

    def test_model_dir_still_wins(self):
        self.put(maya.HY4, self.rels())
        self.assertEqual(maya.hy4_dir(args(model_dir=str(self.root / "mine")), self.models, {}, self.QUANT),
                         self.root / "mine")


class LingDefaultFolder(FolderBase):
    """Ling-3.2-air: the size's real name (<models>/Ling-3.2-air-Maya-S) over the bare <models>/Ling-3.2-air."""

    KEY = "maya-s"

    def names(self):
        return list(maya.ling_entry(self.KEY)["files"])

    def test_the_size_folder_is_used(self):
        d = self.put(maya.ling_table(self.KEY), self.names())
        self.assertEqual(maya.ling_dir(args(), self.models, {}, self.KEY), d)

    def test_an_empty_models_folder_keeps_the_default(self):
        self.assertEqual(maya.ling_dir(args(), self.models, {}, self.KEY), self.models / maya.LING)

    def test_a_gguf_of_the_user_s_own_looks_no_folder(self):
        """(key None: no published size, so nothing to look for - the bare folder, where their file is.)"""
        self.put(maya.LING, ["my-own-quant.gguf"])
        self.assertEqual(maya.ling_dir(args(), self.models, {}, None), self.models / maya.LING)

    def test_model_dir_still_wins(self):
        self.put(maya.ling_table(self.KEY), self.names())
        self.assertEqual(maya.ling_dir(args(model_dir=str(self.root / "mine")), self.models, {}, self.KEY),
                         self.root / "mine")

    def test_the_folder_of_the_setup_before_still_wins(self):
        d = self.root / "my-folder"
        d.mkdir()
        prev = {"installer": {"ling_quant": self.KEY, "model_dir": str(d)}}
        self.put(maya.ling_table(self.KEY), self.names())
        self.assertEqual(maya.ling_dir(args(), self.models, prev, self.KEY), d)


if __name__ == "__main__":
    unittest.main()