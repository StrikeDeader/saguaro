"""tools/test_settings_schema.py - config/settings.toml and its validator (PLAN-p2a items 1-2; SPEC CFG-1;
PLAN-p6-settings-complete: the complete file).

  * the schema: COMPLETE (1.4 P6 item 1) - every user-facing knob the server and the setup take today
    has its key (COMPLETE_KEYS, the plan's enumeration), the p2a seeds among them; each with its type,
    default, range, the rule id it serves and a one-line doc, and the old flag / config key it replaces
    (`replaces`); the defaults keep 1.3.10 behaviour (shared, no caps, every conversation guaranteed,
    Turbo off, profiles honoured); the env marker is false for every key - a new setting goes to the
    schema, never to env (item 3's ban);
  * the validator: unknown keys (at any depth), type errors, range errors and value errors, each
    reported with the key's path and the rule id; no key silently dropped - validate() reports every key
    it cannot accept and resolve() refuses; validate_config reads a model config's "settings" block.
    The withdrawn keys (REMOVED_KEYS - force_config, Ken 12-17 p3-force UPDATE 1, D-041) are the one
    exception: neither reported nor checked, dropped by resolve() - an old config naming one is
    otherwise ignored (UPDATE 1 item 5);
  * the complete file's additions (1.4 P6): `replaces` (the old flag / config key a key replaces), `free`
    tables (the user's own subtables - mcp_servers), union types (a value of any one scalar type), a
    table's field without a default (an absent field stays absent); a top-level leaf still always carries
    its default;
  * the CLI: a config with a bad settings block exits 1 naming the key and the rule, a good one 0.

CPU only, no engine, no GPU: python -m unittest tools.test_settings_schema -v
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402
from serve import turbo_live  # noqa: E402  the schema's turbo range pins today's validation

RULE_ID = re.compile(r"^[A-Z]+-[0-9A-Za-z]+$")

# The p2a seeds (the keys P3-P5 needed) - still all here, still at their 1.3.10-behaviour defaults,
# oom_priority among them (p3-foreign-pressure item B); force_config is withdrawn (REMOVED_KEYS, D-041).
SEED_KEYS = {"memory_mode", "oom_priority", "ram_cap_mib", "vram_cap_mib",
             "full_context_conversations", "turbo", "ignore_machine_profile",
             # settings-1311-env-to-toml: 1.3.11's kernel switches, converted - the engine's reads ride
             # with the seeds (test_cfg7_completeness's MECHANISM_SEEDS is this set)
             "spec_pipe", "spec_pipe_rows", "spec_pipe_chain", "spec_pipe_gate", "spec_pipe_copy",
             "spec_pipe_copy_rows", "spec_pipe_adapt", "spec_pipe_rows_lo", "spec_pipe_gate_lo",
             "hc_p40", "qkv_packed", "p40_shgate", "attn_p40", "p40_expert", "router_p40",
             "router_p40_dry", "scores_p40", "topk_p40",
             # env-reads-1313-settings: the 1.3.12/1.3.13 reads, converted - same ride with the seeds
             "dirty_cap_mb", "qsa_beside", "gdn_p40", "prefill_mmq_skip", "sm61_dense_mmq",
             "sm61_dense_mmq_skip", "sm61_pattn_scores"}
# The complete file (1.4 P6 item 1): every user-facing knob the server and the setup take today - the
# CLI flags of serve/server.py and saguaro.py, the config JSON keys - has its key (the plan's list; the
# exclusions - actions, test/internal flags, the build toolchain, the install inputs, the env mechanism,
# the install descriptors, the QFN engine's own keys, the Turbo toggle's record, the MCP server
# descriptors' fields - are reasoned in config/settings.toml's header and REPORT-p6-settings-complete;
# the gaps the CFG-7 completeness scan found - mcp, mtp, user_args, vram_elastic - and the exclusions
# they reasoned are in PLAN-p6-cfg7-completeness's REPORT and tools/test_cfg7_completeness.py).
COMPLETE_KEYS = {"aliases", "allow", "api_key", "attn_p40", "backend", "cors_origins", "dirty_cap_mb",
                 "drafter", "drafting",
                 "exit_on_fail", "fit_max_tokens", "full_context_conversations", "gdn_p40", "gpus", "hc_p40",
                 "host", "idle_unload_s", "ignore_machine_profile", "layer_split", "live_prices",
                 "load_by_name", "loop_guard", "max_context", "mcp", "mcp_servers", "memory_mode",
                 "mmap_experts", "model_management", "mtp", "no_peer", "oom_priority", "open_browser", "parallel",
                 "p40_expert", "p40_shgate", "pin_model", "port", "prefill_mmq_skip",
                 "priority", "priority_idle_s", "qkv_packed", "qsa_beside", "ram_budget_gib", "ram_cap_mib",
                 "rank_ceiling",
                 "reasoning_effort", "router_p40", "router_p40_dry", "scores_p40",
                 "sampling", "session_saves", "slot_save_path", "sm61_dense_mmq", "sm61_dense_mmq_skip", "sm61_pattn_scores",
                 "spec_pipe", "spec_pipe_adapt", "spec_pipe_chain",
                 "spec_pipe_copy", "spec_pipe_copy_rows", "spec_pipe_gate", "spec_pipe_gate_lo", "spec_pipe_rows",
                 "spec_pipe_rows_lo", "thinking_budget", "tokenizer", "topk_p40", "turbo",
                 "turn_log", "user_args", "vision", "vram_cap_mib", "vram_elastic", "vram_reserve_mib"}

EXPECTED_DEFAULTS = {
    "aliases": [],
    "allow": [],
    "api_key": "",
    "attn_p40": True,
    "backend": "cuda",
    "cors_origins": [],
    "dirty_cap_mb": 512,
    "drafter": "mtp",
    "drafting": "auto",
    "exit_on_fail": False,
    "fit_max_tokens": False,
    "full_context_conversations": "parallel",
    "gdn_p40": True,
    "gpus": [0],
    "hc_p40": "auto",
    "host": "127.0.0.1",
    "idle_unload_s": 0,
    "ignore_machine_profile": False,
    "layer_split": "auto",
    "live_prices": False,
    "load_by_name": False,
    "loop_guard": True,
    "max_context": 32768,
    "mcp": {},
    "mcp_servers": {},
    "memory_mode": "shared",
    "mmap_experts": "auto",
    "model_management": True,
    "mtp": True,
    "no_peer": False,
    "oom_priority": "neutral",
    "open_browser": True,
    "parallel": 1,
    "p40_expert": True,
    "p40_shgate": True,
    "pin_model": False,
    "port": 8080,
    "prefill_mmq_skip": "",
    "priority": "normal",
    "priority_idle_s": 5,
    "qkv_packed": "auto",
    "qsa_beside": 2,
    "ram_budget_gib": "auto",
    "ram_cap_mib": 0,
    "rank_ceiling": 5,
    "reasoning_effort": "auto",
    "router_p40": 16,
    "router_p40_dry": True,
    "sampling": {},
    "scores_p40": True,
    "session_saves": "on",
    "slot_save_path": "",
    "sm61_dense_mmq": False,
    "sm61_dense_mmq_skip": "",
    "sm61_pattn_scores": "exact",
    "spec_pipe": False,
    "spec_pipe_adapt": 0.0,
    "spec_pipe_chain": 7,
    "spec_pipe_copy": 6,
    "spec_pipe_copy_rows": 8,
    "spec_pipe_gate": 0.69,
    "spec_pipe_gate_lo": 0.2,
    "spec_pipe_rows": 4,
    "spec_pipe_rows_lo": 2,
    "thinking_budget": "model",
    "tokenizer": "",
    "topk_p40": True,
    "turbo": {"available": False, "level": {"drop": 0, "skip": "off"}},
    "turn_log": False,
    "user_args": [],
    "vision": {},
    "vram_cap_mib": [],
    "vram_elastic": False,
    "vram_reserve_mib": "auto",
}


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the house rule), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def _walk(spec, prefix=""):
    """Every entry of the schema as (dotted path, spec)."""
    for key, entry in spec.items():
        yield f"{prefix}{key}", entry
        yield from _walk(entry["fields"], f"{prefix}{key}.")


class SchemaFile(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def test_the_file_is_the_one_it_seems(self):
        self.assertEqual(SS.SCHEMA_PATH, ROOT / "config" / "settings.toml")
        self.assertTrue(SS.SCHEMA_PATH.is_file())

    def test_every_seed_key_is_there(self):
        # (the p2a seeds, kept: the keys P3-P5 need are all still seeded)
        self.assertTrue(SEED_KEYS <= set(self.schema), f"missing seeds: {SEED_KEYS - set(self.schema)}")

    def test_the_file_is_complete(self):
        # (1.4 P6 item 1: every user-facing knob the server and the setup take today has its key - the
        # plan's enumeration; a knob without a key, or a key dropped, fails here)
        self.assertEqual(set(self.schema), COMPLETE_KEYS)

    def test_turbo_is_the_models_table(self):
        turbo = self.schema["turbo"]
        self.assertEqual(turbo["type"], "table")
        self.assertEqual(set(turbo["fields"]), {"available", "level"})
        self.assertEqual(set(turbo["fields"]["level"]["fields"]), {"drop", "skip"})

    def test_every_entry_carries_its_fields(self):
        for path, entry in _walk(self.schema):
            t = entry["type"]
            if isinstance(t, list):
                self.assertTrue(t, path)
                for member in t:
                    self.assertIn(member, SS.SCALARS, path)
            else:
                self.assertIn(t, SS.TYPES, path)
            self.assertTrue(entry["rule"].strip(), path)
            self.assertTrue(entry["doc"].strip(), path)
            self.assertNotIn("\n", entry["doc"], path)
            self.assertIsInstance(entry["env"], bool, path)
            if "." not in path and t != "table":
                # (a top-level leaf always resolves: the p2a pin.  A table's field may stay absent -
                # sampling's fields, vision's files: an absent field stays absent, step 1's addition)
                self.assertIn("default", entry, path)
            for old in entry.get("replaces") or []:
                self.assertIsInstance(old, str, path)
                self.assertTrue(old.strip(), path)

    def test_the_rule_ids_are_spec_rules(self):
        for path, entry in _walk(self.schema):
            for rule in entry["rule"].split(","):
                self.assertRegex(rule.strip(), RULE_ID, f"{path}: {rule}")

    def test_no_key_may_come_from_env(self):
        # (the ban, item 3: a new setting goes to config/settings.toml, never to env)
        for path, entry in _walk(self.schema):
            self.assertFalse(entry["env"], f"{path} must not be readable from env")

    def test_the_defaults_keep_1310_behaviour(self):
        self.assertEqual(SS.defaults(self.schema), EXPECTED_DEFAULTS)

    def test_the_turbo_range_is_todays(self):
        # (serve/turbo_live.py validates the same shape today: drop 0..DROP_MAX, skip off|ssd|ram)
        drop = self.schema["turbo"]["fields"]["level"]["fields"]["drop"]
        skip = self.schema["turbo"]["fields"]["level"]["fields"]["skip"]
        self.assertEqual((drop["min"], drop["max"]), (0, turbo_live.DROP_MAX))
        self.assertEqual(skip["choices"], list(turbo_live.SKIP_LEVELS))


class SchemaSelfCheck(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="settings-schema-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _refused(self, text, why):
        p = self.dir / "schema.toml"
        p.write_text(text, encoding="utf-8")
        with self.assertRaises(ValueError, msg=why) as cm:
            SS.load_schema(p)
        return str(cm.exception)

    def test_a_version_it_does_not_read_is_refused(self):
        self.assertIn("version", self._refused(
            'schema = 2\n[settings.x]\ntype = "bool"\nrule = "CTX-1"\ndoc = "d"\ndefault = false\n', "version"))

    def test_an_entry_without_its_fields_is_refused(self):
        for missing, why in (("rule", "rule"), ("doc", "doc"), ("default", "default")):
            lines = ['schema = 1', '[settings.x]', 'type = "bool"']
            if missing != "rule":
                lines.append('rule = "CTX-1"')
            if missing != "doc":
                lines.append('doc = "d"')
            if missing != "default":
                lines.append("default = false")
            self.assertIn(why, self._refused("\n".join(lines) + "\n", missing))

    def test_a_table_with_a_default_of_its_own_is_refused(self):
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.t]\ntype = "table"\nrule = "CTX-1"\ndoc = "d"\ndefault = {}\n'
            '[settings.t.x]\ntype = "bool"\nrule = "CTX-1"\ndoc = "d"\ndefault = false\n', "table default"))

    def test_an_inverted_range_is_refused(self):
        self.assertIn("min", self._refused(
            'schema = 1\n[settings.x]\ntype = "int"\nrule = "CTX-1"\ndoc = "d"\ndefault = 0\n'
            "min = 5\nmax = 1\n", "inverted"))

    def test_a_default_that_is_not_its_type_is_refused(self):
        # NITS-141 p2a-settings-toml N2: load_schema checked a leaf's default for presence, never shape
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.x]\ntype = "int"\nrule = "CTX-1"\ndoc = "d"\ndefault = "abc"\n',
            "int default"))
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.x]\ntype = "bool"\nrule = "CTX-1"\ndoc = "d"\ndefault = 1\n',
            "bool default"))
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.x]\ntype = ["int", "bool"]\nrule = "CTX-1"\ndoc = "d"\ndefault = "s"\n',
            "union default"))

    def test_a_default_outside_its_range_is_refused(self):
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.x]\ntype = "int"\nrule = "CTX-1"\ndoc = "d"\ndefault = 9\n'
            "min = 0\nmax = 5\n", "range"))

    def test_an_array_default_with_a_bad_item_is_refused(self):
        self.assertIn("default", self._refused(
            'schema = 1\n[settings.x]\ntype = "array"\nrule = "CTX-1"\ndoc = "d"\n'
            'item_type = "int"\ndefault = [1, "two"]\n', "array default"))

    def test_a_default_equal_to_the_sentinel_is_kept(self):
        # the sentinel is how TOML writes "unset" (the key's own default): full_context_conversations'
        # "parallel" and the ram_budget_gib/vram_reserve_mib rows' "auto" are exactly this shape
        p = self.dir / "schema.toml"
        p.write_text('schema = 1\n[settings.x]\ntype = "int"\nrule = "CTX-1"\ndoc = "d"\n'
                     'default = "parallel"\nsentinel = "parallel"\n', encoding="utf-8")
        self.assertEqual(SS.load_schema(p)["x"]["default"], "parallel")


class CompleteFileFields(unittest.TestCase):
    """The entry additions 1.4 P6's complete file needs (PLAN-p6-settings-complete): `replaces`, `free`
    tables, union types, a table field's optional default - each accepted when well formed, refused when
    not.  Built on scratch schema files, not the real one."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="settings-schema-p6-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _refused(self, body):
        p = self.dir / "schema.toml"
        p.write_text("schema = 1\n" + body, encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            SS.load_schema(p)
        return str(cm.exception)

    def _load(self, body):
        p = self.dir / "schema.toml"
        p.write_text("schema = 1\n" + body, encoding="utf-8")
        return SS.load_schema(p)

    def test_replaces_is_a_list_of_old_forms(self):
        schema = self._load('[settings.x]\ntype = "int"\nrule = "CTX-3"\ndoc = "d"\ndefault = 0\n'
                            'replaces = ["--x", "x"]\n')
        self.assertEqual(schema["x"]["replaces"], ["--x", "x"])
        for bad in ('replaces = "--x"\n', "replaces = []\n", 'replaces = ["", "x"]\n', "replaces = [1]\n"):
            self.assertIn("replaces", self._refused(
                '[settings.x]\ntype = "int"\nrule = "CTX-3"\ndoc = "d"\ndefault = 0\n' + bad), bad)

    def test_a_free_table_takes_the_users_own_subtables(self):
        schema = self._load('[settings.mcp]\ntype = "table"\nrule = "CFG-1"\ndoc = "d"\nfree = true\n')
        self.assertTrue(schema["mcp"]["free"])
        self.assertEqual(schema["mcp"]["fields"], {})
        # (any server name, Claude Desktop's shape: accepted as it is, never unknown; resolve keeps it)
        self.assertEqual(SS.validate({"mcp": {"anything": {"command": "x"}, "url": "y"}}, schema), [])
        self.assertEqual(SS.resolve({"mcp": {"a": {"command": "x"}}}, schema)["mcp"], {"a": {"command": "x"}})
        self.assertEqual(SS.resolve({}, schema)["mcp"], {})
        self.assertEqual(SS.validate({"mcp": "no"}, schema)[0].kind, "type")

    def test_free_belongs_to_a_table_and_takes_no_entries(self):
        self.assertIn("free", self._refused(
            '[settings.x]\ntype = "int"\nrule = "CTX-3"\ndoc = "d"\ndefault = 0\nfree = true\n'))
        self.assertIn("free", self._refused(
            '[settings.t]\ntype = "table"\nrule = "CTX-1"\ndoc = "d"\nfree = true\n'
            '[settings.t.x]\ntype = "bool"\nrule = "CTX-1"\ndoc = "d"\ndefault = false\n'))
        self.assertIn("free", self._refused(
            '[settings.t]\ntype = "table"\nrule = "CTX-1"\ndoc = "d"\nfree = "yes"\n'))

    def test_a_union_type_takes_any_of_its_scalars(self):
        schema = self._load('[settings.x]\ntype = ["int", "string"]\nrule = "CFG-1"\ndoc = "d"\n'
                            'default = "auto"\nmin = 1\nmax = 100\n')
        self.assertEqual(SS.validate({"x": 50}, schema), [])
        self.assertEqual(SS.validate({"x": "high"}, schema), [])
        self.assertEqual(SS.validate({"x": 1}, schema), [])
        self.assertEqual(SS.validate({"x": 100}, schema), [])
        problems = SS.validate({"x": 200}, schema)
        self.assertEqual([(p.key, p.kind) for p in problems], [("x", "type")])
        self.assertIn("int in [1, 100]", str(problems[0]))
        self.assertEqual(SS.validate({"x": True}, schema)[0].kind, "type")   # (a bool is no int here)
        self.assertEqual(SS.validate({"x": 1.5}, schema)[0].kind, "type")    # (nor a float)
        self.assertEqual(SS.resolve({"x": "high"}, schema)["x"], "high")

    def test_a_malformed_union_is_refused(self):
        head = '[settings.x]\nrule = "CTX-1"\ndoc = "d"\n'
        for bad in ('type = ["table"]\n', "type = []\n", 'type = ["int", "int"]\n', 'type = ["nope"]\n',
                    'type = ["bool", "string"]\nmin = 1\ndefault = "x"\n',      # min belongs to a numeric member
                    'type = ["int", "float"]\nchoices = ["a"]\ndefault = 1\n'):  # choices belong to a string
            self.assertTrue(self._refused(head + bad), bad)

    def test_a_tables_field_may_stay_absent(self):
        # (sampling's fields, vision's files: an absent field stays absent - the caller's own default)
        schema = self._load('[settings.t]\ntype = "table"\nrule = "CTX-1"\ndoc = "d"\n'
                            '[settings.t.x]\ntype = "float"\nrule = "CTX-1"\ndoc = "d"\nmin = 0\n')
        self.assertNotIn("default", schema["t"]["fields"]["x"])
        self.assertEqual(SS.validate({"t": {}}, schema), [])
        self.assertEqual(SS.validate({"t": {"x": -1}}, schema)[0].kind, "range")
        self.assertEqual(SS.resolve({"t": {"x": 1.5}}, schema)["t"], {"x": 1.5})
        self.assertEqual(SS.resolve({}, schema)["t"], {})

    def test_a_top_level_leaf_still_carries_its_default(self):
        # (the p2a pin, kept: an absent user setting resolves to a value)
        self.assertIn("default", self._refused(
            '[settings.x]\ntype = "int"\nrule = "CTX-1"\ndoc = "d"\n'))


class Validate(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def test_empty_settings_are_valid(self):
        self.assertEqual(SS.validate({}, self.schema), [])

    def test_a_good_settings_block_is_valid(self):
        good = {"memory_mode": "dedicated", "ram_cap_mib": 4096,
                "vram_cap_mib": [0, 8192], "full_context_conversations": 2,
                "ignore_machine_profile": True,
                "turbo": {"available": True, "level": {"drop": 3, "skip": "ssd"}}}
        self.assertEqual(SS.validate(good, self.schema), [])

    def test_a_withdrawn_key_is_ignored_not_reported(self):
        """p3-force UPDATE 1 item 5 (Ken 12-17, D-041): force_config is withdrawn - a config still naming
        it is neither reported nor checked (its value is not even type-checked): one warning - the engine's
        reader, settings_file.hpp, warns at load - and otherwise ignored."""
        self.assertEqual(SS.validate({"force_config": True}, self.schema), [])
        self.assertEqual(SS.validate({"force_config": "yes"}, self.schema), [])
        self.assertEqual(SS.removed_keys_found({"force_config": "yes", "memory_mode": "shared"}),
                         ["force_config"])
        self.assertNotIn("force_config", SS.resolve({"force_config": True}, self.schema))

    def test_an_unknown_key_is_reported_with_its_path(self):
        problems = SS.validate({"nope": 1}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems], [("nope", "unknown", None)])
        self.assertIn("settings.toml", problems[0].message)

    def test_an_unknown_nested_key_is_reported_with_its_path(self):
        problems = SS.validate({"turbo": {"mode": "fast"}}, self.schema)
        self.assertEqual([(p.key, p.kind) for p in problems], [("turbo.mode", "unknown")])

    def test_a_type_error_names_the_key_and_the_rule(self):
        problems = SS.validate({"memory_mode": 5, "ram_cap_mib": True}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems],
                         [("memory_mode", "type", "MEM-11"), ("ram_cap_mib", "type", "CTX-3")])

    def test_a_range_error_names_the_key_and_the_rule(self):
        problems = SS.validate({"ram_cap_mib": -1, "full_context_conversations": -5}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems],
                         [("full_context_conversations", "range", "CTX-3"),
                          ("ram_cap_mib", "range", "CTX-3")])
        self.assertIn("at least 0", str(problems[0]))

    def test_a_choice_error_names_the_key_and_the_rule(self):
        problems = SS.validate({"memory_mode": "cluster"}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems], [("memory_mode", "value", "MEM-11")])
        self.assertIn("shared", problems[0].message)

    def test_the_sentinel_is_accepted_and_nothing_else(self):
        self.assertEqual(SS.validate({"full_context_conversations": "parallel"}, self.schema), [])
        problems = SS.validate({"full_context_conversations": "many"}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems],
                         [("full_context_conversations", "value", "CTX-3")])

    def test_array_items_are_checked(self):
        self.assertEqual(SS.validate({"vram_cap_mib": [0, 4096]}, self.schema), [])
        problems = SS.validate({"vram_cap_mib": [0, -1, "x"]}, self.schema)
        self.assertEqual([(p.key, p.kind) for p in problems],
                         [("vram_cap_mib[1]", "range"), ("vram_cap_mib[2]", "type")])

    def test_table_fields_are_checked(self):
        problems = SS.validate({"turbo": {"available": "true", "level": {"drop": 10}}}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems],
                         [("turbo.available", "type", "DET-6"), ("turbo.level.drop", "range", "DET-6")])

    def test_nothing_is_dropped_and_nothing_is_changed(self):
        settings = {"force_config": True, "nope": 1, "memory_mode": "cluster",
                    "turbo": {"available": False, "mode": "fast"}}
        before = json.dumps(settings, sort_keys=True)
        problems = SS.validate(settings, self.schema)
        self.assertEqual(json.dumps(settings, sort_keys=True), before)
        self.assertEqual({p.key for p in problems}, {"nope", "memory_mode", "turbo.mode"})
        self.assertEqual({p.kind for p in problems}, {"unknown", "value"})

    def test_problems_come_in_key_order(self):
        problems = SS.validate({"turbo": {"z": 1, "a": 2}, "zzz": 3, "aaa": 4}, self.schema)
        self.assertEqual([p.key for p in problems], ["aaa", "turbo.a", "turbo.z", "zzz"])


class Resolve(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def test_resolve_fills_every_default(self):
        self.assertEqual(SS.resolve({}, self.schema), EXPECTED_DEFAULTS)
        got = SS.resolve({"memory_mode": "dedicated"}, self.schema)
        self.assertEqual(got["memory_mode"], "dedicated")
        self.assertEqual({k: v for k, v in got.items() if k != "memory_mode"},
                         {k: v for k, v in EXPECTED_DEFAULTS.items() if k != "memory_mode"})

    def test_resolve_drops_a_withdrawn_key(self):
        """p3-force UPDATE 1 item 5 (Ken 12-17, D-041): the withdrawn force_config does not ride into the
        effective settings - it is dropped, not kept and not reported."""
        got = SS.resolve({"force_config": True, "memory_mode": "dedicated"}, self.schema)
        self.assertNotIn("force_config", got)
        self.assertEqual(got["memory_mode"], "dedicated")

    def test_resolve_merges_tables_over_the_field_defaults(self):
        got = SS.resolve({"turbo": {"available": True}}, self.schema)
        self.assertEqual(got["turbo"], {"available": True, "level": {"drop": 0, "skip": "off"}})

    def test_resolve_keeps_the_sentinel(self):
        # (mapping "parallel" to the config's parallel count is the caller's - P3)
        self.assertEqual(SS.resolve({}, self.schema)["full_context_conversations"], "parallel")

    def test_resolve_refuses_what_validate_refuses(self):
        with self.assertRaises(SS.SettingsError) as cm:
            SS.resolve({"nope": 1, "memory_mode": "cluster"}, self.schema)
        self.assertEqual({p.key for p in cm.exception.problems}, {"nope", "memory_mode"})
        self.assertIn("nope", str(cm.exception))


class ValidateConfig(unittest.TestCase):
    def setUp(self):
        self.schema = SS.load_schema()

    def test_a_config_without_a_settings_block_is_valid(self):
        self.assertEqual(SS.validate_config({"exe": "bin/saguaro-qfn"}, self.schema), [])

    def test_a_config_with_a_settings_block(self):
        self.assertEqual(SS.validate_config({"settings": {"memory_mode": "dedicated"}}, self.schema), [])

    def test_a_bad_block_is_reported_under_its_settings_prefix(self):
        problems = SS.validate_config({"settings": {"memory_mode": "x"}}, self.schema)
        self.assertEqual([(p.key, p.kind, p.rule) for p in problems],
                         [("settings.memory_mode", "value", "MEM-11")])

    def test_a_block_that_is_not_a_table(self):
        problems = SS.validate_config({"settings": []}, self.schema)
        self.assertEqual([(p.key, p.kind) for p in problems], [("settings", "type")])

    def test_a_config_that_is_not_an_object(self):
        problems = SS.validate_config("not a config", self.schema)
        self.assertEqual([(p.key, p.kind) for p in problems], [("<config>", "type")])


class Cli(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="settings-schema-cli-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _run(self, cfg):
        p = self.dir / "cfg.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = SS.main([str(p)])
        return rc, out.getvalue()

    def test_a_good_config_exits_0(self):
        rc, out = self._run({"exe": "bin/saguaro-qfn", "settings": {"memory_mode": "shared"}})
        self.assertEqual(rc, 0)
        self.assertEqual(out, "")

    def test_a_bad_config_exits_1_naming_the_key_and_the_rule(self):
        rc, out = self._run({"settings": {"memory_mode": "cluster", "nope": 1}})
        self.assertEqual(rc, 1)
        self.assertIn("settings.memory_mode", out)
        self.assertIn("MEM-11", out)
        self.assertIn("settings.nope", out)


if __name__ == "__main__":
    unittest.main()