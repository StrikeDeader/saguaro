"""tools/test_settings_mapping.py - the old-form mapping (1.4 P6 item 1; PLAN-p6-settings-complete:
"Old flags/keys keep working, mapped to the key, with a one-line deprecation note in the log.  Tests for
the mapping and the generator.").

  * replaced_by(): every schema entry's `replaces` - the old flag ("--port") / config JSON key ("gpu") -
    mapped to the settings key that replaces it; no old form maps to two keys, every entry's list is
    well formed, and the real file's mapping carries the plan's examples (--port -> port, gpu -> gpus,
    --context -> max_context, reasoning_budget_tokens -> thinking_budget, mcpServers -> mcp_servers,
    vision_off -> vision, --no-speed-calibration -> drafting);
  * deprecated_flags() / deprecated_keys(): what a command line / a config actually uses - a token equal
    to the flag or "--flag=value" counts, an action flag with no key (--setup) and a value that merely
    looks like one do not; a config's key counts whatever its value; nothing is changed;
  * deprecation_note(): ONE line (never a newline) naming every old form and its key, the count right,
    None when no old form is in use, flags=False skipping the command line (serve/server.py's rule when
    saguaro.py spawned it with --parent-pipe: the parent passes the flags, the user typed none);
  * the wiring: both entry points call it (serve/server.py's main() - flags unless --parent-pipe, plus
    the config's keys; saguaro.py's main() - its own flags), and the old forms keep working: the note is
    message only, no value anywhere is touched.

CPU only, no engine, no GPU: python -m unittest tools.test_settings_mapping -v
"""
from __future__ import annotations

import copy
import sys
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402


class TheMapping(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()
        self.mapping = SS.replaced_by(self.schema)

    def test_no_old_form_maps_to_two_keys(self):
        # (the dict would silently keep the last: count the schema's lists against the mapping)
        listed = sum(len(entry.get("replaces") or []) for _path, entry in SS._walk(self.schema))
        self.assertEqual(listed, len(self.mapping))

    def test_the_plans_examples_map(self):
        for old, key in (("--port", "port"), ("gpu", "gpus"), ("--gpu", "gpus"), ("--gpus", "gpus"),
                         ("--context", "max_context"), ("--parallel", "parallel"),
                         ("thinking_budget", "thinking_budget"),
                         ("reasoning_budget_tokens", "thinking_budget"),
                         ("mcpServers", "mcp_servers"), ("--mcp-config", "mcp_servers"),
                         ("vision_off", "vision"), ("--no-vision", "vision"),
                         ("--no-speed-calibration", "drafting"), ("--session-saves", "session_saves"),
                         ("--idle-unload", "idle_unload_s"), ("--vram-reserve-mib", "vram_reserve_mib"),
                         ("--ram-budget-gib", "ram_budget_gib"), ("--mmap-experts", "mmap_experts"),
                         ("--draft", "drafter"), ("--pin-model", "pin_model"),
                         ("--fit-max-tokens", "fit_max_tokens"), ("--slot-save-path", "slot_save_path"),
                         ("--exit-on-fail", "exit_on_fail"), ("--allow", "allow"),
                         ("--api-key", "api_key"), ("--host", "host"), ("--backend", "backend")):
            self.assertEqual(self.mapping.get(old), key, old)

    def test_every_mapped_key_exists(self):
        top = set(self.schema)
        for old, key in self.mapping.items():
            head = key.split(".")[0]
            self.assertIn(head, top, f"{old} -> {key}")
            self.assertTrue(old.startswith("--") or old == old.strip(), old)

    def test_a_nested_replaces_would_name_its_path(self):
        # (none today: only top-level keys carry replaces - the function walks the whole tree anyway)
        schema = {"t": {"type": "table", "rule": "CFG-1", "doc": "d", "env": False, "fields": {
            "x": {"type": "bool", "rule": "CFG-1", "doc": "d", "env": False,
                  "replaces": ["--x"], "fields": {}}}}}
        self.assertEqual(SS.replaced_by(schema), {"--x": "t.x"})


class DeprecatedForms(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def test_flags_a_line_uses(self):
        argv = ["saguaro.py", "--port", "9000", "--gpu", "0,1", "--setup", "--yes"]
        self.assertEqual(SS.deprecated_flags(argv, self.schema),
                         [("--gpu", "gpus"), ("--port", "port")])   # sorted by the flag; --setup has no key

    def test_a_flag_with_its_value_attached_counts(self):
        self.assertEqual(SS.deprecated_flags(["server.py", "--idle-unload=600"], self.schema),
                         [("--idle-unload", "idle_unload_s")])

    def test_a_value_that_looks_like_a_flag_does_not(self):
        self.assertEqual(SS.deprecated_flags(["saguaro.py", "--model", "--gpu-ish", "--plain"],
                                             self.schema), [])
        self.assertEqual(SS.deprecated_flags(["saguaro.py", "--env", "SAGUARO_X=--port"],
                                             self.schema), [])

    def test_a_config_uses_its_keys_whatever_their_values(self):
        cfg = {"gpu": [0, 1], "host": "127.0.0.1", "model_name": "x", "exe": "bin/saguaro-qfn"}
        self.assertEqual(SS.deprecated_keys(cfg, self.schema),
                         [("gpu", "gpus"), ("host", "host")])

    def test_a_config_that_is_not_a_dict_carries_none(self):
        self.assertEqual(SS.deprecated_keys(None, self.schema), [])
        self.assertEqual(SS.deprecated_keys("not a config", self.schema), [])

    def test_forms_are_flags_first_each_group_sorted(self):
        cfg = {"api_key": "k", "port": 1}
        argv = ["server.py", "--context", "8192"]
        self.assertEqual(SS.deprecated_forms(argv, cfg, self.schema),
                         [("--context", "max_context"), ("api_key", "api_key"), ("port", "port")])

    def test_nothing_is_changed(self):
        cfg = {"gpu": 0, "priority": "low"}
        argv = ["server.py", "--port", "1"]
        before_cfg, before_argv = copy.deepcopy(cfg), list(argv)
        SS.deprecated_forms(argv, cfg, self.schema)
        self.assertEqual(cfg, before_cfg)
        self.assertEqual(argv, before_argv)


class TheNote(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def all_read(self):
        return mock.patch.dict(SS.BLOCK_READERS, dict.fromkeys(self.schema, "server"))

    def test_no_old_form_no_line(self):
        self.assertIsNone(SS.deprecation_note(["saguaro.py", "--setup"], {"exe": "bin/x"}, self.schema))

    def test_one_line_naming_every_form_and_its_key(self):
        # (every key read from the block, as a finished settings file would have it)
        with self.all_read():
            note = SS.deprecation_note(["server.py", "--port", "9000"], {"gpu": [0, 1]}, self.schema)
        self.assertIsNotNone(note)
        self.assertNotIn("\n", note)
        self.assertTrue(note.startswith("[saguaro] "))
        self.assertIn("2 old setting forms", note)
        self.assertIn("--port -> settings.port", note)
        self.assertIn("gpu -> settings.gpus", note)

    def test_a_form_whose_key_nothing_reads_from_the_block_is_not_named(self):
        # (the block does not replace it: following such a note would lose the setting)
        self.assertIsNone(SS.deprecation_note(["server.py", "--port", "9000"], {"gpu": [0, 1], "api_key": "k"},
                                              self.schema, driver="batch"))
        self.assertIn("1 old setting form still working", SS.deprecation_note(
            ["server.py", "--port", "9000"], {"gpu": [0, 1], "no_peer": True}, self.schema, driver="batch"))

    def test_the_singular_counts(self):
        with self.all_read():
            note = SS.deprecation_note(["server.py", "--port", "9000"], {}, self.schema)
        self.assertIn("1 old setting form still working", note)

    def test_flags_false_skips_the_command_line(self):
        # (serve/server.py's rule when saguaro.py spawned it with --parent-pipe)
        with self.all_read():
            note = SS.deprecation_note(["server.py", "--port", "9000"], {"host": "127.0.0.1"},
                                       self.schema, flags=False)
        self.assertIn("host -> settings.host", note)
        self.assertNotIn("--port", note)
        self.assertIsNone(SS.deprecation_note(["server.py", "--port", "9000"], {}, self.schema,
                                              flags=False))

    def test_the_real_argv_and_config_need_no_scaffolding(self):
        # (the functions' defaults: this process's argv - no old form here - and a config of none)
        self.assertIsNone(SS.deprecation_note(cfg={}))


class TheWiring(unittest.TestCase):
    """The old forms keep working: the note is message only - both entry points print it and change
    nothing else, so every flag / config key behaves exactly as it does today."""

    def test_both_entry_points_call_it(self):
        server = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        saguaro = (ROOT / "saguaro.py").read_text(encoding="utf-8")
        self.assertIn("deprecation_note", server)
        self.assertIn("deprecation_note", saguaro)

    def test_the_server_suppresses_the_flags_when_saguaro_spawned_it(self):
        # (saguaro.py passes --port/--host/--api-key/--gpu/--open to the server it starts: the user typed
        #  none of them, so a spawned server says nothing about the flags - the config's keys still say)
        src = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        i = src.index("deprecation_note")
        window = src[max(0, i - 400):i + 200]
        self.assertIn("--parent-pipe", window)
        self.assertIn("flags=", window)


if __name__ == "__main__":
    unittest.main()