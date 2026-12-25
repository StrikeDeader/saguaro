"""tools/test_toolchain_check.py - PLAN-p11-toolchain-check (P11 item 3, D-014): the setup checks the toolchain
per card set up front, from the detected cards - which toolchain each set needs, which toolkits are installed (all
the roots, not only PATH), and either picks the right one or stops before any build with one clear line.  The
check's machinery (nvcc_range, pick_nvcc, find_nvcc, nvcc_candidates, toolkit_hint, mixed_toolchain_note,
cuda_arch_refusal and check_pc's own problems list) mostly landed with u4 and the Pascal work; this module pins
the plan's clauses on fake cards and fake toolkit roots (no GPU, no engine, no nvcc run, no network):

  - the window per card set: Pascal / Volta need CUDA 12.x (CUDA 13 dropped them), Blackwell needs 12.8 or
    newer, a Turing-or-newer set has no upper bound (nvcc_range);
  - the pick: the newest toolkit that fits the set; with only an unfitting one installed it is reported, not
    built with (pick_nvcc, find_nvcc);
  - every root: a toolkit CUDA_HOME points at is a candidate beside PATH's and CUDA_PATH's (nvcc_candidates);
  - the mixed box (the plan's P40 + newer): needs both toolchains - said, before any build, with what the setup
    does about it (mixed_toolchain_note, check_pc's warn); one-class sets get no line;
  - the stop before any build: a set CUDA 13 cannot build for, with only 13.x installed, ends check_pc with the
    reason and the per-OS hint, nothing compiled (check_pc's problems).

    python -m unittest tools.test_toolchain_check -v
"""

from pathlib import Path
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402


def args(**kw):
    base = dict(model=None, qfn_quant=None, hy4_quant=None, mm3_quant=None, ds4_quant=None, ik2_quant=None,
                qwen4_quant=None, qwen4_key=None, model_dir=None, models_dir=None, gguf_dir=None, draft=None,
                backend="cuda", yes=True, check=False, port=None, host=None, api_key=None, env=[], no_vision=False,
                context=None, gpus=None, gpu=None, repack=False, parallel=None, drafting=None, calibrate=False,
                download_model=False, vision_dir=None, rebuild=False, nvcc=None, host_compiler=None, cuda_arch=None,
                isa_floor="auto", vram_reserve_mib=None)
    base.update(kw)
    return SimpleNamespace(**base)


def card(index, name, vram, arch, driver="580.95.05"):
    return {"index": index, "name": name, "vram_gb": vram, "arch": arch, "driver": driver}


P40 = card(0, "Tesla P40", 24.0, "61")            # (Pascal: the older toolchain's card)
T4 = card(1, "Tesla T4", 15.0, "75")              # (Turing: newer than the CUDA 13 cut)
MIXED_BOX = [P40, T4]                             # (the plan's mixed box: P40 + newer)


class ToolchainWindow(unittest.TestCase):
    """The window per card set (nvcc_range) and the pick inside it (pick_nvcc): fake arch lists only."""

    def test_the_window_per_card_set(self):
        self.assertEqual(maya.nvcc_range([61]), ((12, 0), (13, 0)))     # (Pascal: CUDA 13 dropped it)
        self.assertEqual(maya.nvcc_range([70]), ((12, 0), (13, 0)))     # (Volta too)
        self.assertEqual(maya.nvcc_range([75]), ((12, 0), None))        # (Turing and newer: no upper bound)
        self.assertEqual(maya.nvcc_range([86]), ((12, 0), None))
        self.assertEqual(maya.nvcc_range([120]), ((12, 8), None))       # (Blackwell needs 12.8)
        self.assertEqual(maya.nvcc_range([61, 89]), ((12, 0), (13, 0)))  # (mixed: the oldest card decides)
        self.assertEqual(maya.nvcc_range([61, 120]), ((12, 8), (13, 0)))  # (and the newest's floor applies)

    def test_the_pick_is_the_newest_that_fits(self):
        found = [("/c132", (13, 2)), ("/c128", (12, 8)), ("/c120", (12, 0))]
        self.assertEqual(maya.pick_nvcc(found, [61]), ("/c128", (12, 8)))    # (13.2 cannot build Pascal)
        self.assertEqual(maya.pick_nvcc(found, [86]), ("/c132", (13, 2)))    # (newest alone: no upper bound)
        self.assertEqual(maya.pick_nvcc(found, [120]), ("/c132", (13, 2)))   # (12.0 is below Blackwell's floor)
        self.assertEqual(maya.pick_nvcc([("/c132", (13, 2))], [61]), ("/c132", (13, 2)))  # (only 13: reported)
        self.assertEqual(maya.pick_nvcc([], [61]), (None, None))             # (nothing installed)
        self.assertEqual(maya.pick_nvcc([("/x", None)], [61]), (None, None))  # (a toolkit that will not answer)

    def test_the_hint_names_the_per_os_fix(self):
        with patch.object(maya, "WIN", False):
            self.assertIn("CUDA 12.x", maya.toolkit_hint([61]))          # (Volta and Pascal need 12.x)
            self.assertIn("nvidia-cuda-toolkit", maya.toolkit_hint([61]))  # (the Ubuntu package, said)
            self.assertIn("cuda-toolkit-12-8", maya.toolkit_hint([120]))  # (Blackwell: 12.8 or newer)
        with patch.object(maya, "WIN", True):
            self.assertIn("12.8", maya.toolkit_hint([86]))               # (Windows: the toolkit download)
            self.assertIn("Volta (V100) and Pascal need 12.x", maya.toolkit_hint([61]))

    def test_the_mixed_note_says_both_and_what_is_done(self):
        note = maya.mixed_toolchain_note([61, 89])
        self.assertIsNotNone(note)
        self.assertIn("sm_61", note)                                   # (the older class, named)
        self.assertIn("sm_89", note)                                   # (the newer one)
        self.assertIn("CUDA 12.x", note)                               # (what the older cards need)
        self.assertIn("both classes", note)                            # (and that the build covers both)
        self.assertIn("D-014", note)                                   # (the decision it comes from)
        self.assertEqual(maya.mixed_toolchain_note([89, 61]), note)    # (the order of the set does not matter)
        for one_class in ([61], [70], [75], [86], [120], [], None):
            self.assertIsNone(maya.mixed_toolchain_note(one_class))    # (a one-class set: no line)


class ToolkitRoots(unittest.TestCase):
    """find_nvcc and nvcc_candidates on fake toolkit roots (folders made here, nvcc never run): every root the
    plan names is a candidate, and the pick takes the newest that fits the card set."""

    def test_a_fake_root_pair_picks_the_fitting_toolkit(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            r12, r13 = t / "cuda-12.8", t / "cuda-13.0"
            nv12, nv13 = r12 / "bin" / "nvcc", r13 / "bin" / "nvcc"
            for nv in (nv12, nv13):
                nv.parent.mkdir(parents=True)
                nv.touch()
            vers = {str(nv12): (12, 8), str(nv13): (13, 0)}
            with patch.object(maya, "nvcc_candidates", return_value=[str(nv12), str(nv13)]), \
                    patch.object(maya.S, "nvcc_version", side_effect=lambda c: vers.get(c)):
                self.assertEqual(maya.find_nvcc([61]), (str(nv12), (12, 8)))   # (Pascal: the 12.x, not the 13)
                self.assertEqual(maya.find_nvcc([86]), (str(nv13), (13, 0)))   # (newer alone: the newest)
                self.assertEqual(maya.find_nvcc([61, 86]), (str(nv12), (12, 8)))  # (mixed: the oldest decides)
                self.assertEqual(maya.find_nvcc([61], given=str(nv13)),        # (--nvcc: used as given, version read)
                                 (str(nv13), (13, 0)))

    def test_a_root_whose_nvcc_will_not_answer_is_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            nv = Path(t) / "cuda-x" / "bin" / "nvcc"
            nv.parent.mkdir(parents=True)
            nv.touch()
            with patch.object(maya, "nvcc_candidates", return_value=[str(nv)]), \
                    patch.object(maya.S, "nvcc_version", return_value=None):
                self.assertEqual(maya.find_nvcc([86]), (None, None))     # (reported as missing, not built with)

    def test_cuda_home_is_a_candidate_beside_path_and_cuda_path(self):
        """The plan's 'all CUDA roots, not only PATH': a toolkit CUDA_HOME points at (an installer's or a shell's
        variable, without CUDA_PATH set) is found like the others."""
        with tempfile.TemporaryDirectory() as t:
            home = Path(t) / "cuda-12.8"
            (home / "bin").mkdir(parents=True)
            (home / "bin" / "nvcc").touch()
            with patch.object(maya, "WIN", False), \
                    patch.dict(os.environ, {"CUDA_HOME": str(home), "CUDA_PATH": ""}), \
                    patch.object(maya.shutil, "which", return_value=None), \
                    patch.object(Path, "glob", autospec=True, side_effect=lambda p, pat: iter([])):
                cands = maya.nvcc_candidates()
            self.assertIn(str(home / "bin" / "nvcc"), cands)
            self.assertIn("/usr/bin/nvcc", cands)                        # (the distribution's own, as before)


class SetupSaysSo(unittest.TestCase):
    """check_pc end to end on fake card lists (no GPU): the mixed box is told before any build, the one-class box
    gets no line, and a box CUDA 13 cannot build for stops with the reason and the hint - nothing compiled."""

    def check(self, family, found, nvcc):
        out = io.StringIO()
        ps = [patch.object(maya.S, "gpus", return_value=found),
              patch.object(maya.sys, "platform", "linux"),
              patch.object(maya, "WIN", False), patch.object(maya.S, "WIN", False),
              patch.object(maya.S, "ARM", False),
              patch.object(maya.S, "is_wsl", return_value=False),
              patch.object(maya.S, "cpu_info", return_value=("Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz", True, True)),
              patch.object(maya.S, "out", return_value="g++ (test) 13.3"),
              patch.object(maya.S, "page_file_gb", return_value=None),
              patch.object(maya, "oomd_active", return_value=False),
              patch.object(maya, "mem_gb", return_value=(200.0, 190.0)),
              patch.object(maya, "find_nvcc", return_value=nvcc),
              patch.object(maya.shutil, "which", side_effect=lambda c, *r: "/usr/bin/g++" if c == "g++" else None),
              patch.object(maya, "pick_cmake", return_value=None),
              patch.object(maya, "select_build_backend", lambda b: None)]
        for p in ps:
            p.start()
        try:
            with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
                try:
                    pc = maya.check_pc(args(backend="cuda"), family)
                except SystemExit:
                    pc = None
                return out.getvalue(), pc
        finally:
            for p in ps:
                p.stop()

    def test_the_mixed_box_is_told_and_sets_up(self):
        text, pc = self.check("glm", MIXED_BOX, ("/usr/local/cuda-12.8/bin/nvcc", (12, 8)))
        self.assertIsNotNone(pc)                                        # (the setup goes on: 12.x builds both)
        self.assertIn("mixed card set", text)                           # (P11 item 3: said, before any build)
        self.assertIn("sm_61", text)
        self.assertIn("sm_75", text)
        self.assertIn("CUDA toolkit 12.8", text)                        # (and the toolkit that fits, named)
        self.assertNotIn("cannot build", text)

    def test_a_one_class_box_gets_no_mixed_line(self):
        text, pc = self.check("glm", [T4], ("/usr/local/cuda-13.0/bin/nvcc", (13, 0)))
        self.assertIsNotNone(pc)
        self.assertNotIn("mixed card set", text)
        text, pc = self.check("glm", [P40], ("/usr/local/cuda-12.8/bin/nvcc", (12, 8)))
        self.assertIsNotNone(pc)
        self.assertNotIn("mixed card set", text)

    def test_pascal_with_only_cuda_13_stops_before_any_build(self):
        text, pc = self.check("glm", [P40], ("/usr/local/cuda-13.2/bin/nvcc", (13, 2)))
        self.assertIsNone(pc)                                           # (the setup stops there)
        self.assertIn("cannot build for these GPUs", text)              # (the reason)
        self.assertIn("CUDA 12.0 or newer but older than 13.0", text)   # (what the set needs)
        self.assertIn("Pascal need CUDA 12.x", text)                    # (the hint with the packages)

    def test_a_mixed_box_with_only_cuda_13_is_told_and_stops(self):
        """The mixed box with nothing that fits: the 'needs both' line is said AND the stop names the missing
        12.x - the plan's 'stops before any build with one clear line' on the mixed shape."""
        text, pc = self.check("glm", MIXED_BOX, ("/usr/local/cuda-13.2/bin/nvcc", (13, 2)))
        self.assertIsNone(pc)
        self.assertIn("mixed card set", text)
        self.assertIn("cannot build for these GPUs", text)
        self.assertIn("Pascal need CUDA 12.x", text)


if __name__ == "__main__":
    unittest.main()