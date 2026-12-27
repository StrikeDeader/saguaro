"""tools/test_setup_restored.py - the seven restorations the all-quants port (saguaro/q1-all-quants-port-142,
step 4, bbdf501295) defined but never wired: setup_build_meta, aside_checkout_conflicts, plan_engine_env,
put_files_back, engine_knows, ds4_default_quant, qfn_peer_of.

The port's definitions sit at the end of its saguaro.py with no caller anywhere in the tree, so its suite
passed while the behaviours were dead.  Every test here therefore pairs the function with its caller:
a wiring assertion (the call appears in the caller's own source) and, where it is cheap, a behavioural one.
The wiring assertions fail on the port tip; the behavioural ones pin what the wiring must do.

CPU only, no engine, no card: python -m unittest tools.test_setup_restored -v
"""
import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402


def wired(caller, call):
    """True when `call` appears in `caller`'s own source (not merely defined somewhere in the module)."""
    return call in inspect.getsource(caller)


class SetupBuildMeta(unittest.TestCase):
    def test_wired_into_build_step(self):
        self.assertTrue(wired(maya.build_step, "setup_build_meta(a, pc, meta"),
                            "build_step never asks setup_build_meta for the migration rebuild's record")

    def test_hip_record_carries_rocm_and_archs(self):
        pc = {"backend": "hip", "rocm": "7.1", "rocm_bin": "/rocm/bin", "archs": ["gfx1201"],
              "gpus": [{"index": 0}, {"index": 1}]}
        out = maya.setup_build_meta(SimpleNamespace(isa_floor="auto"), pc, {"backend": "hip", "src": "x"})
        self.assertEqual((out["rocm"], out["lib_dirs"], out["archs"], out["gpu_ids"]),
                         ("7.1", ["/rocm/bin"], ["gfx1201"], [0, 1]))
        self.assertEqual(out["src"], "x")

    def test_cuda_record_carries_tools(self):
        pc = {"backend": "cuda", "nvcc": "/cuda/bin/nvcc", "archs": ["75"], "gpus": [{"index": 2}]}
        out = maya.setup_build_meta(SimpleNamespace(isa_floor="7.5"), pc, {"targets": ["maya"]},
                                   host_compiler="/usr/bin/gcc")
        self.assertEqual((out["nvcc"], out["host_compiler"], out["isa_floor"], out["gpu_ids"]),
                         ("/cuda/bin/nvcc", "/usr/bin/gcc", "7.5", [2]))


class AsideCheckoutConflicts(unittest.TestCase):
    def test_wired_into_checkout_ref(self):
        self.assertTrue(wired(maya.checkout_ref, "aside_checkout_conflicts(ref)"),
                            "checkout_ref never asides untracked leftovers the ref tracks")

    def test_untracked_hit_is_asided(self):
        class R:
            def __init__(self, stdout="", returncode=0):
                self.stdout, self.returncode = stdout, returncode
        calls = iter([R("stale.py\0"), R("stale.py\0"), R("stale.py\0")])
        with mock.patch.object(maya, "_git", lambda *a, **k: next(calls)), \
                mock.patch.object(maya, "_aside_moves", return_value=["stale.py"]) as moves:
            self.assertEqual(maya.aside_checkout_conflicts("deadbeef" * 5), ["stale.py"])
        self.assertTrue(moves.called)

    def test_no_untracked_is_a_noop(self):
        class R:
            stdout, returncode = "", 0
        with mock.patch.object(maya, "_git", lambda *a, **k: R()), \
                mock.patch.object(maya, "_aside_moves") as moves:
            self.assertEqual(maya.aside_checkout_conflicts("deadbeef" * 5), [])
        moves.assert_not_called()


class PlanEngineEnv(unittest.TestCase):
    def test_wired_into_plan_verdict(self):
        self.assertTrue(wired(maya.plan_verdict, "plan_engine_env(read_json(cfg_path))"),
                            "plan_verdict never runs the plan engine in the config's card environment")

    def test_qfn_config_uses_the_qfn_child_env(self):
        with mock.patch.object(maya, "config_family", return_value="qfn"), \
                mock.patch("serve.qfn_engine.child_env", return_value={"CUDA_VISIBLE_DEVICES": "1"}) as env:
            self.assertEqual(maya.plan_engine_env({"exe": "/bin/x"}), {"CUDA_VISIBLE_DEVICES": "1"})
        env.assert_called_once_with({"exe": "/bin/x"})


class PutFilesBack(unittest.TestCase):
    def test_wired_into_do_update(self):
        src = inspect.getsource(maya.do_update)
        self.assertIn("put_files_back(engine_records)", src)
        self.assertIn("put_files_back(reader_records)", src)

    def test_restores_bytes_and_removes_new_files(self):
        with tempfile.TemporaryDirectory() as t:
            old, new = Path(t) / "old.json", Path(t) / "new.json"
            old.write_bytes(b"before")
            kept = maya.files_before(old, new)
            old.write_bytes(b"after"); new.write_bytes(b"built")
            maya.put_files_back(kept)
            self.assertEqual(old.read_bytes(), b"before")
            self.assertFalse(new.exists())


class EngineKnows(unittest.TestCase):
    def test_wired_into_bench_compare(self):
        self.assertTrue(wired(maya.bench_compare, 'engine_knows(ocfg["exe"], "--settings-file")'),
                            "bench_compare never asks whether the other engine knows --settings-file")

    def test_option_in_bytes_and_absent(self):
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t) / "engine"
            exe.write_bytes(b"usage: --help --settings-file <cfg>")
            self.assertTrue(maya.engine_knows(exe, "--settings-file"))
            self.assertFalse(maya.engine_knows(exe, "--no-such-option"))
            self.assertTrue(maya.engine_knows(Path(t) / "missing", "--settings-file"))


class Ds4DefaultQuant(unittest.TestCase):
    def test_wired_into_choose_ds4_quant(self):
        self.assertTrue(wired(maya.choose_ds4_quant, "ds4_default_quant(hip)"),
                            "choose_ds4_quant never defaults to the fit-based ds4_default_quant")

    def test_fallback_default_is_the_fit_pick_not_the_old_first(self):
        # (no tree, no previous pick: the flat fallback's default is ds4_default_quant - UD-IQ2_XXS on a
        #  big PC, where the old menu defaulted to Maya-S / DS4_DEFAULT_QUANT)
        pick = mock.Mock(side_effect=lambda title, intro, opts, default, yes, *a, **k: default)
        with mock.patch.object(maya, "tree_choose", return_value=None), \
                mock.patch.object(maya.S, "gpus", return_value=[{"arch": 86, "vram_gb": 24}]), \
                mock.patch.object(maya, "mem_gb", return_value=(186.0, 150.0)), \
                mock.patch.object(maya, "choose", pick):
            got = maya.choose_ds4_quant(SimpleNamespace(backend="cuda", yes=True, check=False), {})
            # (inside the patches: ds4_default_quant reads mem_gb and the cards - called outside them it read this
            #  machine, and on a 32 GB Mac it answered gguf-iq1_s where the big PC's default is gguf-iq2_xxs)
            self.assertEqual(maya.ds4_default_quant(False), "gguf-iq2_xxs")
        self.assertEqual(got, "gguf-iq2_xxs")


class QfnPeerOf(unittest.TestCase):
    def test_wired_into_write_config_qfn_and_set_up_qfn(self):
        self.assertTrue(wired(maya.write_config_qfn, "qfn_peer_of(lay, pc, quant, old, profile_ok)"),
                            "write_config_qfn never asks qfn_peer_of for the peer tier")
        self.assertTrue(wired(maya.set_up_qfn, "qfn_peer_of(lay, pc, quant, prev, True)"),
                            "set_up_qfn's layout line never asks qfn_peer_of")

    def test_mismatched_pair_fires(self):
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 24}, {"index": 1, "vram_gb": 8}]}
        lay = {"layer_split": {"split": [1, 1]}, "kv_resident": 0}
        pair = maya.qfn_peer_of(lay, pc, "ud-q4_k_xl", {}, True)
        self.assertIsNotNone(pair)
        self.assertEqual((pair[0]["vram_gb"], pair[1]["vram_gb"]), (24, 8))

    def test_equal_cards_keep_the_split(self):
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 16}, {"index": 1, "vram_gb": 16}]}
        self.assertIsNone(maya.qfn_peer_of({"layer_split": {}, "kv_resident": 0}, pc, "ud-q4_k_xl", {}, True))


if __name__ == "__main__":
    unittest.main()
