"""tools/test_slot_keep.py - tools/ds4/slot_keep_test.py's environment, without a GPU: a model config's DeepSeek
settings reach the engine the test starts (a unified-memory APU's DS4_POOL_GB), the test's own slot settings win
over the config's, and the work folder the tools that keep conversations run in (slot_keep_test.work_folder) sits
under the repo's scratch/ and is gone at exit (pairs-leftovers: the pairs tests left their saved conversations in
/tmp - 13.8 GB once).

    python -m unittest tools.test_slot_keep -v
"""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent / "ds4")]
import slot_keep_test as SK  # noqa: E402


class ConfigEnv(unittest.TestCase):
    def env_of(self, env: dict) -> dict:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "maya-ds4.json"
            path.write_text(json.dumps({"exe": "engine", "args": [], "env": env}), encoding="utf-8")
            return SK.config_env(str(path))

    def test_the_engines_settings_reach_it_under_its_names(self):
        self.assertEqual(self.env_of({"DS4_POOL_GB": "88", "SAGUARO_DS4_STREAM": "0", "SAGUARO_DS4_SLOT_CAP": 8}),
                         {"DS4_POOL_GB": "88", "SAGUARO_DS4_STREAM": "0", "SAGUARO_DS4_SLOT_CAP": "8"})

    def test_another_engines_settings_stay_out(self):
        self.assertEqual(self.env_of({"SAGUARO_GLM_RAM_GB": "65", "SAGUARO_GLM_SLOTS": "0", "CUDA_VISIBLE_DEVICES": "1"}),
                         {})


class EngineEnv(unittest.TestCase):
    def test_the_tests_slot_settings_win_over_a_config(self):
        self.assertEqual(SK.engine_env({"SAGUARO_DS4_SLOT_KEEP": "0", "SAGUARO_DS4_SLOT_DIR": "/elsewhere"}, True,
                                       "/tmp/slots", None),
                         {"SAGUARO_DS4_SLOT_KEEP": "1", "SAGUARO_DS4_SLOT_DIR": "/tmp/slots"})

    def test_the_cap_is_passed_only_when_the_run_sets_one(self):
        self.assertEqual(SK.engine_env({"DS4_POOL_GB": "88"}, False, "/tmp/slots", 0.05),
                         {"DS4_POOL_GB": "88", "SAGUARO_DS4_SLOT_KEEP": "0", "SAGUARO_DS4_SLOT_DIR": "/tmp/slots",
                          "SAGUARO_DS4_SLOT_GB": "0.05"})
        self.assertNotIn("SAGUARO_DS4_SLOT_GB", SK.engine_env({}, False, "/tmp/slots", None))


class WorkFolder(unittest.TestCase):
    """pairs-leftovers: the work folder the tools that keep conversations run in - where the engine's saved
    conversations land - is under the repo's scratch/ (a run's saves reach many GB; /tmp is often RAM-backed) and
    is gone at exit, however the run ended.  No card: the folder's own lifecycle, in a child process whose exit
    the test waits for."""

    def test_the_folder_is_under_scratch_and_gone_at_exit(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import slot_keep_test as SK;"
                "print(SK.work_folder('ds4-worktest-'))")
        out = subprocess.run([sys.executable, "-c", code, str(Path(SK.__file__).resolve().parent)],
                             capture_output=True, text=True, check=True)
        path = Path(out.stdout.strip().splitlines()[-1])
        self.assertEqual(path.name[:13], "ds4-worktest-")
        self.assertEqual(path.parent.name, "scratch")          # (the repo's own working folder, not /tmp)
        self.assertFalse(path.exists())                        # (the child exited: atexit took the folder and its saves)

    def test_the_pairs_tools_take_their_folders_from_work_folder(self):
        """The two tools whose saved conversations filled /tmp (parallel_test.py, slot_image_test.py) call
        work_folder and never mkdtemp on their own."""
        for name in ("parallel_test.py", "slot_image_test.py"):
            src = (Path(SK.__file__).resolve().parent / name).read_text(encoding="utf-8")
            self.assertNotIn("mkdtemp", src, name)
            self.assertIn("work_folder(", src, name)


if __name__ == "__main__":
    unittest.main()
