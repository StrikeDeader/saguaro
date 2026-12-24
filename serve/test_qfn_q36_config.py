"""serve/test_qfn_q36_config.py - what the server hands the Qwen3.6-35B-A3B engine (arch qwen35moe): the config's pictures
("vision" section -> --vision) and parallel requests ("parallel": N -> --batch N), as for Flash-Next's engine.

    python -m unittest serve.test_qfn_q36_config
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from serve.qfn_engine import engine_args, layer_split_of, parallel_args


def cfg(**kw):
    base = {"arch": "qwen35moe", "exe": "strata", "args": ["--native", "/m/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
                                                           "--max-context", "32768", "--prefill", "auto", "--mtp", "2"]}
    base.update(kw)
    return base


class CleanRepeatableEnv(unittest.TestCase):
    """Isolates SAGUARO_REPEATABLE from this process: with the switch set in the shell, parallel_args returns []
    under the mode and these modules' --batch assertions would fail (the mode itself is tested in
    serve.test_qfn_repeatable)."""
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        os.environ.pop("SAGUARO_REPEATABLE", None)


class Q36Config(CleanRepeatableEnv):
    def test_parallel_becomes_batch(self):
        a = engine_args(cfg(parallel=4))
        self.assertEqual(a[a.index("--batch") + 1], "4")
        # PLAN-solo-loop-removal step 3: with no "parallel" - or 1 - the args carry --batch 1: the one slot
        # answers every request in turn, the path every install runs (the solo loop is gone)
        b = engine_args(cfg())
        self.assertEqual(b[b.index("--batch") + 1], "1")
        c = engine_args(cfg(parallel=1))
        self.assertEqual(c[c.index("--batch") + 1], "1")

    def test_more_than_the_window_is_said(self):
        with mock.patch("builtins.print") as pr:
            a = engine_args(cfg(parallel=12))
        self.assertEqual(a[a.index("--batch") + 1], "12")          # the engine caps it at 8 and says so
        self.assertTrue(any("at most 8" in str(c) for c in pr.call_args_list))

    def test_a_vision_section_starts_the_engine_with_pictures(self):
        v = {"exe": "strata-vision", "mmproj": "/m/mmproj-F16.gguf", "model": "/m/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
             "gpu": False, "max_tokens": 300}
        self.assertIn("--vision", engine_args(cfg(vision=v)))
        self.assertIn("--vision", engine_args(cfg(vision=v, args=cfg()["args"] + ["--vision"])))
        self.assertEqual(engine_args(cfg(vision=v, args=cfg()["args"] + ["--vision"])).count("--vision"), 1)
        self.assertNotIn("--vision", engine_args(cfg()))

    def test_an_explicit_batch_in_the_args_wins(self):
        c = cfg(parallel=4, args=cfg()["args"] + ["--batch", "2"])
        self.assertEqual(parallel_args(c, c["args"]), [])


class Qwen4SplitConfig(CleanRepeatableEnv):
    """A dense Qwen4 over several cards: the runtime driver's own --split-gpus, never the compiled engine's --layer-split."""
    def test_split_gpus_is_not_a_layer_split(self):
        c = cfg(arch="qwen4exp", gpu=[0, 1], args=["--native", "/m/Qwen4-27B-Q4_K_M.gguf", "--split-gpus", "2"])
        self.assertFalse(layer_split_of(c))
        self.assertNotIn("--layer-split", engine_args(c))

    def test_two_cards_without_it_stay_a_layer_split(self):
        c = cfg(arch="qwen4exp", gpu=[0, 1], args=["--native", "/m/Qwen4-Flash.gguf"])
        self.assertTrue(layer_split_of(c))
        self.assertIn("--layer-split", engine_args(c))


if __name__ == "__main__":
    unittest.main()
