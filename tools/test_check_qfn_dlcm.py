#!/usr/bin/env python3
"""tools/test_check_qfn_dlcm.py - pins the build-tree check of the Pascal L1-caching flag's scope (GitHub #30,
the 1.4.0 rc1 fix) without a CUDA toolkit, a card or a compile:

  * the cache reading and the Pascal test the check makes of a configured tree (the sm_6x entry of
    CMAKE_CUDA_ARCHITECTURES, the -real/-virtual suffixes, "native" resolved through
    CMAKE_CUDA_ARCHITECTURES_NATIVE, 70 / 75 / 86 not Pascal);
  * the two arms' verdicts on a command database: a Pascal configure's Maya targets carry -dlcm=ca on every
    CUDA compile and saguaro-qfn's closure carries none of it; a sm_75+ configure's carries it nowhere; the two
    regression shapes fail (the #30 leak - a flag in saguaro-qfn's commands - and a Maya target that lost the
    flag); a target the arch list filters out (mm3_engine / maya-hy4 on a 61-only list) is named, not failed;
  * the pin that keeps the check and the CMakeLists together: the tool's Maya target list is the root
    CMakeLists.txt's per-target foreach list, the per-target option is in the CMakeLists, and the global
    CMAKE_CUDA_FLAGS append - the leak's shape - is pinned out of it.

Every temp file stays under the worktree's git-ignored scratch/ (the house _scratch_root rule); nothing reaches
/tmp, a card or a compile.  CPU only.

    python3 -m unittest tools.test_check_qfn_dlcm -v
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import check_qfn_dlcm as CQ  # noqa: E402

TOP = (ROOT / "CMakeLists.txt").read_text()


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def _cache(archs: str, native: str = "") -> str:
    text = f"MAYA_ENABLE_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING={archs}\n"
    if native:
        text += f"CMAKE_CUDA_ARCHITECTURES_NATIVE:STRING={native}\n"
    return text


def _cmds(n_cuda: int = 2, flagged: int = 0):
    """Synthetic `ninja -t commands` output: n_cuda CUDA compiles, the first `flagged` of them carrying the
    flag, plus one C++ compile (which the check ignores - the flag is a CUDA-pass flag)."""
    lines = []
    for i in range(n_cuda):
        f = " -Xptxas -dlcm=ca" if i < flagged else ""
        lines.append(f"fake-nvcc{f} --generate-code=arch=compute_61,code=sm_61 -c kernels/k{i}.cu -o k{i}.o")
    lines.append("fake-c++ -c host.cpp -o host.o")
    return 0, lines


def _mayla_table(pascal: bool):
    """Every Maya target present; on a Pascal configure each carries the flag on all its CUDA compiles, on a
    sm_75+ configure none carries it.  mm3_engine / maya-hy4 are absent on the 61-only (Pascal) configure - the
    arch list filters them out (they need sm_70+) - and present on the sm_75+ one."""
    table = {}
    for t in CQ.MAYA_TARGETS:
        if pascal and t in ("mm3_engine", "maya-hy4"):
            continue
        table[t] = _cmds(2, 2 if pascal else 0)
    return table


def _qfn_table(flagged: int = 0):
    table = {t: _cmds(3, flagged) for t in CQ.QFN_TARGETS}
    return table


class FakeBuildDir(unittest.TestCase):
    """A configured-tree skeleton under scratch/ (CMakeCache.txt + build.ninja) with target_commands and the
    ninja lookup patched, so the check's verdict runs on synthetic command databases."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="check-qfn-dlcm-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)
        (self.dir / "build.ninja").write_text("# fake\n")

    def run_check(self, archs: str, native: str, table: dict):
        (self.dir / "CMakeCache.txt").write_text(_cache(archs, native))

        def fake_cmds(build, target, ninja):
            if target not in table:
                return 1, []          # the target is absent from the build
            return table[target]

        with mock.patch.object(CQ, "target_commands", side_effect=fake_cmds), \
                mock.patch.object(CQ.shutil, "which", return_value="ninja"):
            return CQ.check(self.dir)


class TestCacheAndPascal(unittest.TestCase):
    def test_parse_cache(self):
        cache = CQ.parse_cache(_cache("61;61-virtual", "61-real"))
        self.assertEqual(cache["CMAKE_CUDA_ARCHITECTURES"], "61;61-virtual")
        self.assertEqual(cache["CMAKE_CUDA_ARCHITECTURES_NATIVE"], "61-real")
        self.assertEqual(cache["MAYA_ENABLE_CUDA"], "ON")

    def test_pascal_61_and_suffixes(self):
        archs, why = CQ.arch_list(CQ.parse_cache(_cache("61")))
        self.assertIsNone(why)
        self.assertTrue(CQ.is_pascal(archs))
        archs, _ = CQ.arch_list(CQ.parse_cache(_cache("60;61-real;62-virtual")))
        self.assertTrue(CQ.is_pascal(archs))

    def test_native_resolves(self):
        archs, why = CQ.arch_list(CQ.parse_cache(_cache("native", "61-real")))
        self.assertIsNone(why)
        self.assertTrue(CQ.is_pascal(archs))
        archs, why = CQ.arch_list(CQ.parse_cache(_cache("native")))   # no resolved entry in the cache
        self.assertIsNone(archs)
        self.assertIn("resolved list", why)

    def test_not_pascal(self):
        for archs in ("75", "70", "75;86;120", "86-real"):
            self.assertFalse(CQ.is_pascal(CQ.arch_list(CQ.parse_cache(_cache(archs)))[0]), archs)

    def test_cuda_command_and_flag(self):
        self.assertTrue(CQ.is_cuda_command("tools/stamp_cc.py /usr/local/cuda-13.1/bin/nvcc -c a.cu"))
        self.assertFalse(CQ.is_cuda_command("c++ -c a.cpp"))
        self.assertTrue(CQ.has_flag("-Xptxas -dlcm=ca"))
        self.assertFalse(CQ.has_flag("-Xptxas -dlcm=cg"))


class TestVerdicts(FakeBuildDir):
    def test_pascal_pass(self):
        table = _mayla_table(True)
        table.update(_qfn_table(0))
        rc, lines = self.run_check("61", "", table)
        self.assertEqual(rc, 0, "\n".join(lines))
        self.assertTrue(any("PASS" in l for l in lines))
        self.assertTrue(any("mm3_engine: absent" in l for l in lines), "the arch-filtered targets are named")
        self.assertTrue(any("maya_kernels: 2/2" in l for l in lines))
        self.assertTrue(any("qfn saguaro-qfn: no -dlcm=ca" in l for l in lines))

    def test_pascal_regression_qfn_carries_the_flag(self):
        # issue #30's shape: the global append leaked into the engine's commands
        table = _mayla_table(True)
        table.update(_qfn_table(1))
        rc, lines = self.run_check("61", "", table)
        self.assertEqual(rc, 1, "\n".join(lines))
        self.assertTrue(any("qfn saguaro-qfn: FAIL" in l for l in lines))

    def test_pascal_regression_maya_lost_the_flag(self):
        table = _mayla_table(True)
        table["maya_kernels"] = _cmds(2, 0)      # the library the decode's GEMVs live in lost it
        table.update(_qfn_table(0))
        rc, lines = self.run_check("61", "", table)
        self.assertEqual(rc, 1, "\n".join(lines))
        self.assertTrue(any("maya_kernels: FAIL" in l for l in lines))

    def test_non_pascal_carries_it_nowhere(self):
        table = _mayla_table(False)
        table.update(_qfn_table(0))
        rc, lines = self.run_check("75", "", table)
        self.assertEqual(rc, 0, "\n".join(lines))

    def test_non_pascal_regression_flag_present(self):
        table = _mayla_table(False)
        table["maya"] = _cmds(2, 1)
        table.update(_qfn_table(0))
        rc, lines = self.run_check("75", "", table)
        self.assertEqual(rc, 1, "\n".join(lines))

    def test_no_cuda_tree_skips(self):
        (self.dir / "CMakeCache.txt").write_text(_cache("").replace("MAYA_ENABLE_CUDA:BOOL=ON",
                                                                    "MAYA_ENABLE_CUDA:BOOL=OFF"))
        with mock.patch.object(CQ.shutil, "which", return_value="ninja"):
            rc, lines = CQ.check(self.dir)
        self.assertEqual(rc, 77)


class TestCMakeListsPin(unittest.TestCase):
    def test_target_list_is_the_cmake_foreach_list(self):
        # (the maya_mmq instance foreach below also names _t - this one is the list that starts at maya_core)
        m = re.search(r"foreach\(_t\s+(maya_core[^)]+)\)", TOP)
        self.assertIsNotNone(m, "the per-target foreach is gone from CMakeLists.txt")
        self.assertEqual(m.group(1).split(), list(CQ.MAYA_TARGETS),
                         "the tool's Maya list and the CMakeLists' foreach list drifted apart")

    def test_no_global_append_and_the_option_is_there(self):
        self.assertNotIn("string(APPEND CMAKE_CUDA_FLAGS", TOP,
                         "the global CMAKE_CUDA_FLAGS append is back - the #30 leak's shape")
        self.assertIn("set(_maya_pascal_dlcm ON)", TOP)
        self.assertIn("$<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -dlcm=ca>", TOP)
        self.assertIn("add_subdirectory(engines/qfn", TOP)   # the sub-build the flag must not reach


if __name__ == "__main__":
    unittest.main()