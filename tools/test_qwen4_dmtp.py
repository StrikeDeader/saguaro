"""tools/test_qwen4_dmtp.py - the DMTP reference drafter's target-file resolution (engines/qfn/tools/qwen4_dmtp/
dmtp_ref.py's npy_dir() / target()): DMTP_NPY_DIR names the folder with embd.npy and head.npy, the dev box's own
folder is the default only while it is there, and with neither the tool says so instead of failing on a hardcoded
Linux path.  Runs on any host - the folder resolution is patched per case.  The module is loaded by file location
(the way tools/qwen4/test_qwen4_tools.py loads the QFN reader), so engines/qfn/tools never goes on sys.path.

    python -m unittest tools.test_qwen4_dmtp -v
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "dmtp_ref", ROOT / "engines" / "qfn" / "tools" / "qwen4_dmtp" / "dmtp_ref.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


class NpyDir(unittest.TestCase):
    def test_env_names_the_folder(self):
        d = tempfile.mkdtemp()
        with patch.dict(os.environ, {"DMTP_NPY_DIR": d}):
            self.assertEqual(R.npy_dir(), d)

    def test_an_empty_env_is_unset(self):
        with patch.dict(os.environ, {"DMTP_NPY_DIR": ""}), patch("os.path.isdir", return_value=False):
            with self.assertRaises(SystemExit):
                R.npy_dir()

    def test_the_legacy_folder_only_while_it_is_there(self):
        with patch.dict(os.environ, {}, clear=True), patch("os.path.isdir", return_value=True):
            self.assertEqual(R.npy_dir(), R._LEGACY_NPY)
        with patch.dict(os.environ, {}, clear=True), patch("os.path.isdir", return_value=False):
            with self.assertRaises(SystemExit) as cm:
                R.npy_dir()
        self.assertIn("DMTP_NPY_DIR", str(cm.exception))


class Target(unittest.TestCase):
    def test_loads_the_two_files(self):
        d = Path(tempfile.mkdtemp())
        emb, head = np.arange(6, dtype=np.float32).reshape(3, 2), np.ones((2, 3), np.float32)
        np.save(d / "embd.npy", emb)
        np.save(d / "head.npy", head)
        with patch.dict(os.environ, {"DMTP_NPY_DIR": str(d)}):
            e, h = R.target()
        np.testing.assert_array_equal(e, emb)
        np.testing.assert_array_equal(h, head)
        self.assertIsInstance(e, np.memmap)      # (the embedding is mapped, not read whole)


if __name__ == "__main__":
    unittest.main()
