"""p3-engine-settings step 3 (server half; SPEC CFG-1, ERR-12): the config's "settings" block, validated
before the QFN engine spawns (serve/server.py's qfn_settings_args, over tools/settings_schema.py).  The
properties, CPU-only - no engine, no GPU:

  * a problem in the block stops the load as ConfigInvalid ("config_invalid: " + every problem's key, rule and
    message), before the vision encoder and the engine spawn - shown where a failed load is shown today (no new
    Monitor row);
  * a valid block - and a config WITHOUT the block (every 1.3.10 config passes) - gives the engine argv
    --settings-file <absolute path of the model config>: the path, never the values (the settings are
    config-file only, CFG-1, and a path on argv is not the value); the engine reads only the "settings" block
    itself (engines/qfn/include/saguaro_qfn/core/settings_file.hpp, its CPU test tests/core/settings_file_test.cpp);
  * a WITHDRAWN key is ignored, not refused (p3-force UPDATE 1, Ken 12-17, D-041): force_config is gone - a
    config still naming it does not stop the load (the engine's reader warns about it once at load);
  * the drift pin: the engine's known-key set (kSettingsKeys) is config/settings.toml's top-level entries -
    a key the schema names and the engine does not know stops the engine (CFG-1), so the two sets move
    together; a new schema key fails this test until the engine recognises it.

    python -m unittest serve.test_settings_load -v
"""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import ConfigInvalid, qfn_settings_args  # noqa: E402
from tools import settings_schema  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_HPP = ROOT / "engines/qfn/include/saguaro_qfn/core/settings_file.hpp"


def engine_known_keys() -> list:
    """The engine's kSettingsKeys, in the header's order."""
    text = SETTINGS_HPP.read_text(encoding="utf-8")
    m = re.search(r"kSettingsKeys\[\]\s*=\s*\{(.*?)\}", text, re.DOTALL)
    if m is None:
        raise AssertionError(f"{SETTINGS_HPP}: no kSettingsKeys array")
    return re.findall(r'"([^"]+)"', m.group(1))


class SettingsLoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def write_config(self, cfg) -> str:
        path = os.path.join(self._tmp.name, "model_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        return path

    def args_for(self, cfg, path=None) -> list:
        return qfn_settings_args(cfg, path if path is not None else self.write_config(cfg))

    # the flag: the config's absolute path, for a valid block, no block and a null block alike
    def test_valid_block_gives_the_absolute_path(self):
        path = self.write_config({"parallel": 4, "settings": {"memory_mode": "dedicated", "ram_cap_mib": 16384}})
        args = qfn_settings_args({"parallel": 4, "settings": {"memory_mode": "dedicated"}}, path)
        self.assertEqual(args, ["--settings-file", os.path.abspath(path)])
        self.assertTrue(os.path.isabs(args[1]))
        self.assertEqual(os.path.realpath(args[1]), os.path.realpath(path))

    def test_no_block_still_gives_the_flag(self):
        # a 1.3.10 config (no "settings"): valid, and the engine's reader defaults the block
        args = self.args_for({"model": "x", "parallel": 2})
        self.assertEqual(args[:1], ["--settings-file"])
        self.assertTrue(os.path.isabs(args[1]))

    def test_null_block_is_valid(self):
        args = self.args_for({"settings": None})
        self.assertEqual(args[:1], ["--settings-file"])

    def test_every_seeded_key_is_valid(self):
        # one value per key from config/settings.toml, all seven at once: the server accepts what the engine
        # knows (force_config is withdrawn - UPDATE 1, D-041 - and pinned by its own test below)
        cfg = {"settings": {"memory_mode": "dedicated", "oom_priority": "engine_first",
                            "ram_cap_mib": 16384, "vram_cap_mib": [8192, 0],
                            "full_context_conversations": "parallel",
                            "ignore_machine_profile": False, "turbo": {"available": True}}}
        self.assertEqual(self.args_for(cfg)[:1], ["--settings-file"])

    def test_a_withdrawn_key_does_not_stop_the_load(self):
        # (p3-force UPDATE 1, Ken 12-17, D-041: force_config is withdrawn - a config still naming it is
        # ignored, not refused: the engine's reader warns about it once at load)
        args = self.args_for({"settings": {"force_config": True, "memory_mode": "dedicated"}})
        self.assertEqual(args[:1], ["--settings-file"])
        args = self.args_for({"settings": {"force_config": "yes"}})   # not even type-checked
        self.assertEqual(args[:1], ["--settings-file"])

    # a problem stops the load: the key, the rule and the message
    def test_wrong_type_stops(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": {"ram_cap_mib": "4"}})
        msg = str(cm.exception)
        self.assertTrue(msg.startswith("config_invalid: "), msg)
        self.assertIn("settings.ram_cap_mib", msg)
        self.assertIn("CTX-3", msg)          # the rule the schema gives the key
        self.assertIn("expected an int", msg)   # the server schema's type wording (settings_schema.py), not the engine's

    def test_unknown_key_stops(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": {"bogus": 1}})
        msg = str(cm.exception)
        self.assertIn("settings.bogus", msg)
        self.assertIn("CFG-1", msg)

    def test_range_stops(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": {"ram_cap_mib": -1}})
        self.assertIn("settings.ram_cap_mib", str(cm.exception))

    def test_value_stops(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": {"memory_mode": "other"}})
        msg = str(cm.exception)
        self.assertIn("settings.memory_mode", msg)
        self.assertIn("MEM-11", msg)

    def test_every_problem_is_listed(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": {"memory_mode": "other", "ram_cap_mib": -1, "bogus": 1}})
        msg = str(cm.exception)
        for key in ("settings.memory_mode", "settings.ram_cap_mib", "settings.bogus"):
            self.assertIn(key, msg)

    def test_non_table_block_stops(self):
        with self.assertRaises(ConfigInvalid) as cm:
            self.args_for({"settings": 5})
        self.assertIn("expected a settings table", str(cm.exception))

    def test_config_invalid_is_a_runtime_error(self):
        self.assertTrue(issubclass(ConfigInvalid, RuntimeError))

    # the drift pin: the engine's known keys are the schema's top-level entries, exactly (membership; the
    # header keeps the file's order, the schema sorts alphabetically)
    def test_engine_known_keys_pin_the_schema(self):
        self.assertEqual(sorted(engine_known_keys()), sorted(settings_schema.load_schema().keys()))

    # a real 1.3.10 config in the tree passes and carries the flag (the feature-off path).  The existence
    # check is an assertion, not a skip: this is the one test that proves the feature-off path on the real
    # configs, so a moved or renamed config must fail here loudly - a silent `continue` would let the test
    # pass vacuously with nothing to load (nits-g4-141 B11).
    def test_real_configs_pass(self):
        for name in ("Hy4-Flash-Maya-S-IQ2_S.json", "Inkling-2-Mini-UD-Q4_K_XL.json"):
            path = ROOT / "configs" / name
            with self.subTest(config=name):
                self.assertTrue(
                    path.exists(),
                    f"{path} is missing: this test proves the feature-off path on the real 1.3.10 configs; "
                    f"a moved or renamed config must fail here, not skip silently")
                args = qfn_settings_args(json.loads(path.read_text(encoding="utf-8")), path)
                self.assertEqual(args[:1], ["--settings-file"])
                self.assertEqual(os.path.realpath(args[1]), os.path.realpath(path))


if __name__ == "__main__":
    unittest.main()