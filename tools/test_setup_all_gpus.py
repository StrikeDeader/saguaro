"""tools/test_setup_all_gpus.py - issue #4's ask, for every family: ./saguaro.sh --setup --yes takes every suitable
GPU the model's fit uses best - the same choice the interactive default shows - and says which.  Fake PCs only (no
GPU, no engine, no network): the issue's own 2-GPU box (two Tesla P40s, Pascal 6.1, 24 GB, no P2P) and the measured
4-GPU kind (four Tesla T4s, sm_75, 15 GB).

What each family's picker (choose_gpus, as check_pc calls it) answers under --yes:

  - GLM, DeepSeek, MiniMax, Hy4, Ling and Qwen4 split the model's layers: every suitable card (Qwen4 up to the
    split's reach, QF.MAX_GROUP), the best first - the recommended option 1, and --yes takes it;
  - QFN keeps its own fit (qfn_fit.best_gpus: one card of 20 GB or more alone - "no split over the bus" - else
    equal cards): 2x Tesla P40 -> GPU 0 alone, 4x Tesla T4 -> all four (the reference, unchanged);
  - Inkling 2 Mini keeps ik2_fit.layout's (one where the largest holds every expert, else two): 2x Tesla P40 ->
    GPU 0 alone, 4x Tesla T4 -> GPU 0 + GPU 1;
  - a family whose minimum compute capability excludes the box's cards is refused there, as before (MiniMax and
    Hy4 gate at 7.0: the Pascal box is below it).

Issue #4 was Qwen4 borrowing QFN's picker: QFN's one-big-card-of-20-GB rule left the 2x Tesla P40 box on GPU 0
alone under --yes while --gpus 0,1 split it (the compiled engine splits its layers across every card it is
given, measured on 4x Tesla T4).  choose_qwen4_gpus is Qwen4's own now; the picker's own tests live in tools/test_setup_qwen4.py
(Qwen4Gpus), and QFN's unchanged fit is pinned in tools/test_setup_qfn.py (QfnGpus).  check_pc end to end on the
issue's box: both cards in the config, and the setup says which ("using GPU 0 ... + GPU 1 ...").  ERNIE rides
DeepSeek's check (family="deepseek"), so it is not listed on its own.

    python -m unittest tools.test_setup_all_gpus -v
"""

from pathlib import Path
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402
from families import hy4 as HY4F  # noqa: E402
from families import ik2 as IK2F  # noqa: E402
from families import ling as LINGF  # noqa: E402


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


P40_BOX = [card(0, "Tesla P40", 24.0, "61"), card(1, "Tesla P40", 24.0, "61")]   # (the issue #4 box)
T4_BOX = [card(i, "Tesla T4", 15.0, "75") for i in range(4)]                     # (the measured 4-GPU kind)

# Each family's own minimum compute capability, as check_pc prices it (saguaro.py's check_pc).
MIN_CC = {"glm": maya.MIN_CC, "deepseek": maya.DS4_MIN_CC, "minimax": maya.mm3_min_cc(), "hy4": HY4F.MIN_CC,
          "ik2": IK2F.MIN_CC, "ling": LINGF.MIN_CC, "qfn": maya.QF.MIN_CC, "qwen4": maya.QF.MIN_CC}

# The fit's best on each box - what --yes must take and the interactive default must recommend: every suitable card
# for the families that split (Qwen4 up to QF.MAX_GROUP), QFN's and Inkling's own fits; None: the family's minimum
# excludes the box's cards (refused there, as before).
YES_PICK = {                       # 2x P40 box     4x T4 box
    "glm":      ([0, 1],           [0, 1, 2, 3]),
    "deepseek": ([0, 1],           [0, 1, 2, 3]),
    "minimax":  (None,             [0, 1, 2, 3]),   # (gate 7.0: the Pascal box is below it)
    "hy4":      (None,             [0, 1, 2, 3]),   # (gate 7.0)
    "ling":     ([0, 1],           [0, 1, 2, 3]),
    "qfn":      ([0],              [0, 1, 2, 3]),   # (QFN's fit: one big card alone - the reference)
    "qwen4":    ([0, 1],           [0, 1, 2, 3]),   # (issue #4: Qwen4's own fit now, not QFN's)
    "ik2":      ([0],              [0, 1]),         # (ik2_fit.layout: one where the largest holds every expert,
}                                                   #  else two)


class YesTakesTheFitsBest(unittest.TestCase):
    """--yes takes every suitable card the model's fit uses best on both boxes - and the interactive default
    recommends the same set (option 1, "recommended", the default), so the two answers agree."""

    def pick(self, family, found, yes=True):
        with patch.object(maya, "mem_gb", return_value=(200.0, 190.0)), patch.object(maya, "WIN", False):
            return [g["index"] for g in maya.choose_gpus(args(yes=yes), found, MIN_CC[family], family)]

    def test_every_family_on_both_boxes(self):
        for family, (p40, t4) in YES_PICK.items():
            for found, want in ((P40_BOX, p40), (T4_BOX, t4)):
                with self.subTest(family=family, box=f"{len(found)}x {found[0]['name']}"):
                    if want is None:
                        out = io.StringIO()
                        with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
                            with self.assertRaises(SystemExit):
                                self.pick(family, found)
                        self.assertIn("none of the GPUs can run this model", out.getvalue())
                    else:
                        self.assertEqual(self.pick(family, found), want)

    def test_the_interactive_default_is_the_same_choice(self):
        seen = []

        def fake_choose(question, intro, options, default, yes, outro=()):
            seen.append((options, default))
            return default
        for family, (p40, t4) in YES_PICK.items():
            for found, want in ((P40_BOX, p40), (T4_BOX, t4)):
                if want is None:
                    continue                              # (refused before the picker: no question there)
                with self.subTest(family=family, box=f"{len(found)}x {found[0]['name']}"):
                    seen.clear()
                    with patch.object(maya, "choose", fake_choose), \
                            patch.object(maya, "mem_gb", return_value=(200.0, 190.0)), \
                            patch.object(maya, "WIN", False), \
                            patch("sys.stdout", new=io.StringIO()), patch.object(maya.S, "UI", None):
                        got = [g["index"] for g in maya.choose_gpus(args(yes=False), found, MIN_CC[family], family)]
                    self.assertEqual(got, want)
                    self.assertEqual(self.pick(family, found), want)     # (--yes: the same set, no question)
                    if seen:                              # (the picker asked: the fit's best is option 1, the default)
                        options, default = seen[-1]
                        self.assertEqual(default, 0)
                        self.assertEqual(options[0][1], "recommended")


class CheckPcSaysWhich(unittest.TestCase):
    """check_pc end to end on the issue's box (fake cards, no GPU, no engine): Qwen4's cards are both Tesla P40s
    under --yes, and the setup says which it took - "using GPU 0 ... + GPU 1 ...: the model's layers are split
    across the 2".  The generic family (GLM) on the 4-GPU kind names all four the same way."""

    def check(self, family, found):
        out = io.StringIO()
        ps = [patch.object(maya.S, "gpus", return_value=found),
              patch.object(maya.sys, "platform", "linux"),     # (the box is Linux: on a Mac check_pc's darwin stop)
              patch.object(maya, "WIN", False), patch.object(maya.S, "WIN", False),
              patch.object(maya.S, "ARM", False),
              patch.object(maya.S, "is_wsl", return_value=False),
              patch.object(maya.S, "cpu_info", return_value=("Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz", True, True)),
              patch.object(maya.S, "out", return_value="g++ (test) 13.3"),
              patch.object(maya, "oomd_active", return_value=False),
              patch.object(maya, "mem_gb", return_value=(200.0, 190.0)),
              patch.object(maya, "find_nvcc", return_value=("/usr/local/cuda-12.8/bin/nvcc", (12, 8))),
              patch.object(maya.shutil, "which", side_effect=lambda c, *r: "/usr/bin/g++" if c == "g++" else None),
              patch.object(maya, "pick_cmake", return_value=None),
              patch.object(maya, "select_build_backend", lambda b: None)]
        for p in ps:
            p.start()
        try:
            with patch("sys.stdout", new=out), patch.object(maya.S, "UI", None):
                pc = maya.check_pc(args(backend="cuda"), family)
        finally:
            for p in ps:
                p.stop()
        return pc, out.getvalue()

    def test_qwen4_on_the_p40_box(self):
        pc, text = self.check("qwen4", P40_BOX)
        self.assertEqual([g["index"] for g in pc["gpus"]], [0, 1])
        self.assertIn("using GPU 0 (Tesla P40, 24 GB) + GPU 1 (Tesla P40, 24 GB): the model's layers are split "
                      "across the 2", text)

    def test_glm_on_the_t4_box(self):
        pc, text = self.check("glm", T4_BOX)
        self.assertEqual([g["index"] for g in pc["gpus"]], [0, 1, 2, 3])
        self.assertIn("using GPU 0 (Tesla T4, 15 GB) + GPU 1 (Tesla T4, 15 GB) + GPU 2 (Tesla T4, 15 GB) + "
                      "GPU 3 (Tesla T4, 15 GB): the model's layers are split across the 4", text)


if __name__ == "__main__":
    unittest.main()