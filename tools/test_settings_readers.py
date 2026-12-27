"""tools/test_settings_readers.py - who reads a key of a config's "settings" block, and what is said about the rest.

BLOCK_READERS (tools/settings_schema.py) is held against the sources, both ways: the engine's C++ (a key stored by
settings_file.hpp AND used from the loaded settings somewhere else) and every Python function that opens the block.  A
reader added or removed without the table following fails here.  Then the texts: the refusal, the one note for keys
without effect, the one note for switches nothing reads, the old forms' note.

CPU only, no engine, no GPU:  python -m unittest tools.test_settings_readers -v
"""
import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402

ENGINE = ROOT / "engines" / "qfn"
MODEL = ROOT / "models" / "qfn"                # the load half of the engine's main() (qfn_engine.cpp)
READER_HPP = ENGINE / "include" / "saguaro_qfn" / "core" / "settings_file.hpp"
CXX = {".cpp", ".hpp", ".h", ".cu", ".cuh", ".mm", ".metal"}

# Every Python function that touches a config's "settings" block, and what it is to the table: "reader" - the keys it
# takes are read (BLOCK_READERS' reader named with it), "other" - it checks, copies, writes or reports the block and
# changes nothing a server does.
BLOCK_FUNCTIONS = {
    ("saguaro.py", "no_peer_of"): "setup",
    ("tools/calibrate_driver/profile.py", "ignore_machine_profile"): "profile",
    ("tools/turbo_registry.py", "_turbo"): "server",
    ("tools/turbo_registry.py", "declared"): "server",
    ("tools/turbo_registry.py", "problems"): "server",
    ("tools/turbo_registry.py", "migrate_turbo_config"): "server",
    ("serve/qfn_host.py", "to_host"): "other",                     # (hands the whole block to the engine)
    ("saguaro.py", "keep_no_peer"): "other",                       # (carries it over to the next config)
    ("saguaro.py", "inherit_server_settings"): "other",            # (carries refused keys over, so they still refuse)
    ("saguaro.py", "bench_compare"): "other",                      # (warns when the other build cannot read the block)
    ("saguaro.py", "keep_p40_expert"): "other",                    # (writes p40_expert for a P40; the engine reads it)
    ("serve/quality.py", "info"): "other",                         # (the "Speed and accuracy" page reports the block's values; it changes nothing a server does)
    ("tools/settings_schema.py", "qfn_settings_args"): "other",    # (validates; the engine reads)
    ("tools/settings_schema.py", "validate_config"): "other",
    ("tools/settings_schema.py", "_unread_connection_keys"): "other",
    ("tools/settings_schema.py", "unread_note"): "other",
    ("tools/settings_schema.py", "load_schema"): "other",          # (the schema file's own [settings])
    ("tools/migrate_live_config.py", "migrate"): "other",
    ("tools/migrate_live_config.py", "_verify"): "other",           # (reads the moved values back to check them)
    ("tools/migrate_renamed_env.py", "_rewrite_start"): "other",
    ("tools/migrate_renamed_env.py", "migrate"): "other",
    ("tools/migrate_renamed_env.py", "_verify"): "other",
    ("tools/resolved_settings.py", "resolve"): "other",            # (a report)
    ("tools/resolved_settings.py", "_load_settings_toml"): "other",
}
# "settings" keys that are not the config's block: a calibration's result, a request's body, an API answer
NOT_THE_BLOCK = {
    ("saguaro.py", f) for f in ("calibrate_config", "qfn_hardware_calibration", "speed_calibration", "write_config")
} | {("serve/model_api.py", "show_entry"), ("serve/models.py", "listing"), ("serve/server.py", "_models"),
     ("setup.py", "calibrate_config"), ("tools/calibrate_driver/profile.py", "_settings_of"),
     ("tools/calibrate_driver/profile.py", "_strata_gain")} | {
    ("engines/qfn/strata_control/presets.py", f) for f in ("create", "import_preset", "overlay")}


def no_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def engine_reads(reader: str, sources: list) -> set:
    """The keys the engine reads: stored from the block by the reader, and used from the loaded settings elsewhere."""
    stored = set(re.findall(r"\bs\.(?:switches\.)?(\w+)\s*(?:=[^=]|\.push_back)",
                            no_comments(reader).split("inline bool load_settings_file", 1)[1]))
    used = set()
    for text in sources:
        text = no_comments(text)
        used |= set(re.findall(r"\bo\.settings\.(?:switches\.)?(\w+)", text))
        used |= set(re.findall(r"\bkernel_switches\(\)\.(\w+)", text))
        if re.search(r"\bsw\s*=\s*o\.settings\.switches\b", text):
            used |= set(re.findall(r"\bsw\.(\w+)", text))
    return stored & used


def engine_sources() -> list:
    out = []
    for d in (ENGINE / "src", ENGINE / "include", ENGINE / "metal", MODEL):
        for p in sorted(d.rglob("*")):
            if p.suffix in CXX and p != READER_HPP and not p.stem.endswith("_test") and p.is_file():
                out.append(p.read_text(encoding="utf-8", errors="replace"))
    return out


def python_files() -> list:
    out = [ROOT / "saguaro.py", ROOT / "setup.py"]
    for d in ("serve", "tools", "families", "engines/qfn/strata_control"):
        out += sorted((ROOT / d).rglob("*.py"))
    return [p for p in out if not p.name.startswith("test_") and "card_tests" not in p.parts]


def block_functions(name: str, text: str) -> dict:
    """{(file, innermost function): its AST node} of the functions that take "settings" out of something."""
    found = {}

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            here = child if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            key = None
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and \
                    child.func.attr in ("get", "pop") and child.args and isinstance(child.args[0], ast.Constant):
                key = child.args[0].value
            elif isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Constant):
                key = child.slice.value
            if key == "settings":
                found[(name, fn.name if fn else "<module>")] = fn or node
            walk(child, here)
    walk(ast.parse(text), None)
    return found


def keys_taken(node, schema) -> set:
    """The schema's keys a function takes out of a dict (.get("k"), ["k"])."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args and \
                isinstance(n.args[0], ast.Constant):
            out.add(n.args[0].value)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
            out.add(n.slice.value)
    return {k for k in out if k in schema}


class TheTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = SS.load_schema()
        cls.reader = READER_HPP.read_text(encoding="utf-8")
        cls.sources = engine_sources()

    def test_it_names_schema_keys_and_known_readers(self):
        self.assertEqual(set(SS.BLOCK_READERS) - set(self.schema), set())
        self.assertEqual(set(SS.BLOCK_READERS.values()) - set(SS.READER_DRIVERS), set())
        for d in SS.READER_DRIVERS.values():
            self.assertEqual(set(d) - set(SS.DRIVERS), set())

    def test_the_engines_reads_are_the_table(self):
        self.assertEqual(sorted(engine_reads(self.reader, self.sources) & set(self.schema)),
                         sorted(k for k, r in SS.BLOCK_READERS.items() if r == "engine"))

    def test_an_engine_read_that_goes_or_comes_is_seen(self):
        table = {k for k, r in SS.BLOCK_READERS.items() if r == "engine"}
        gone = [t.replace("o.settings.oom_priority", "o.other") for t in self.sources]
        self.assertEqual(table - engine_reads(self.reader, gone), {"oom_priority"})
        gone = [t.replace("kernel_switches().qsa_beside", "2") for t in self.sources]
        self.assertEqual(table - engine_reads(self.reader, gone), {"qsa_beside"})
        gone = self.reader.replace("s.ram_cap_mib = value.inum;", "")
        self.assertEqual(table - engine_reads(gone, self.sources), {"ram_cap_mib"})
        came = self.reader + "\ns.max_context = value.inum;"
        self.assertEqual(engine_reads(came, self.sources + ["x(o.settings.max_context);"]) - table, {"max_context"})
        said = self.sources + ["// o.settings.max_context, one day"]
        self.assertEqual(engine_reads(came, said) - table, set())      # (a comment is no reader)

    def test_only_the_qwen_engine_is_given_the_block(self):
        """The other engines' command lines carry no --settings-file: a new one makes READER_DRIVERS wrong."""
        givers = [p.relative_to(ROOT).as_posix() for p in python_files()   # (as_posix: backslashes on Windows)
                  if re.search(r"""["']--settings-file["']""", p.read_text(encoding="utf-8-sig"))]
        self.assertEqual(givers, ["saguaro.py", "serve/qfn_host.py", "serve/server.py", "tools/gate_plan_precheck.py",
                                  "tools/settings_schema.py"])
        # (saguaro.py and the precheck: --plan, a question to the Qwen engine, no start; serve/server.py: the Qwen
        #  engine's own driver - its start's settings_argv and the card wait's --plan question (wait-for-card-real,
        #  _ask_plan_cards hands the spawn's own config to the engine), both addressed to the Qwen engine alone, so
        #  READER_DRIVERS stands; settings_schema.py: the one builder, for serve/server.py and the measuring tools,
        #  Qwen engine only; serve/qfn_host.py: the same engine loaded inside the model host, from its config alone)
        src = (ROOT / "serve/server.py").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"= qfn_settings_args\(", src)), 1)
        self.assertIn("settings_argv = qfn_settings_args(cfg, config_path)", src.split("def start_qfn(", 1)[1][:3000])

    def test_every_python_function_that_opens_the_block_is_accounted_for(self):
        found = {}
        for p in python_files():
            found.update(block_functions(p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8-sig")))
        self.assertEqual(sorted(set(found) - NOT_THE_BLOCK), sorted(BLOCK_FUNCTIONS),
                         "a function that reads a config's \"settings\" block came or went: BLOCK_READERS and "
                         "BLOCK_FUNCTIONS follow it")
        readers = {}
        for where, what in BLOCK_FUNCTIONS.items():
            if what != "other":
                for k in keys_taken(found[where], self.schema):
                    readers.setdefault(k, set()).add(what)
        self.assertEqual({k: sorted(v) for k, v in readers.items()},
                         {k: [r] for k, r in SS.BLOCK_READERS.items() if r != "engine"})

    def test_a_python_read_that_comes_is_seen(self):
        self.assertEqual(list(block_functions("x.py", 'def f(cfg):\n    return (cfg.get("settings") or {}).get("port")\n')),
                         [("x.py", "f")])

    def test_the_profile_is_the_qwen_drivers(self):
        callers = [p.relative_to(ROOT).as_posix() for p in python_files() if p.parts[-2] != "calibrate_driver"
                   and "machine_tuning_args(" in p.read_text(encoding="utf-8-sig")]
        self.assertEqual(callers, ["serve/qfn_engine.py"])

    def test_every_key_has_a_reader_or_a_form_that_works(self):
        flags, tops = set(), set()
        for p in python_files():
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig"))):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    names = [x.value for x in n.args if isinstance(x, ast.Constant)]
                    if n.func.attr == "add_argument" and p.name in ("saguaro.py", "server.py"):
                        flags |= set(names)
                    elif n.func.attr == "get" and names:
                        tops.add(names[0])
        layer = (ENGINE / "strata_control" / "draft_layer.py").read_text(encoding="utf-8")
        for key, entry in self.schema.items():
            forms = entry.get("replaces") or ()
            if key not in SS.BLOCK_READERS:
                self.assertTrue(forms, f"{key}: nothing reads it and no other form sets it")
            for f in forms:
                if f == "mtp":                                   # (read by the Qwen driver's draft_layer.is_off)
                    self.assertRegex(layer, r"""["']mtp["']""")
                else:
                    self.assertIn(f, flags if f.startswith("--") else tops, f"{key}: nothing takes {f}")


class Refusal(unittest.TestCase):
    SECRET = "sk-do-not-show-7f3a"

    def test_each_connection_key(self):
        for key, value, words, form in (
                ("api_key", self.SECRET, "without an API key", '--api-key or "api_key" at the top level'),
                ("allow", ["192.168.77.0/24"], "every network", '--allow or "allow" at the top level'),
                ("host", "10.77.0.5", "127.0.0.1, this computer only", '--host or "host" at the top level'),
                ("cors_origins", ["http://secret.example"], "no other web pages", 'set it with "cors_origins" at the top')):
            why = SS.connection_refusal({"settings": {key: value}})
            self.assertIsNotNone(why, key)
            self.assertNotIn("\n", why)
            for part in (f'"{key}"', words, form):
                self.assertIn(part, why)
            self.assertNotIn(value if isinstance(value, str) else value[0], why)

    def test_other_spellings(self):
        for name in ("api-key", "apiKey", "API_KEY", "corsOrigins", "Host"):
            self.assertIn(f'"{name}"', SS.connection_refusal({"settings": {name: "x"}}) or "", name)

    def test_the_same_setting_given_properly_starts_a_different_one_does_not(self):
        S = self.SECRET
        same = [({"api_key": S, "settings": {"api_key": S}}, None),
                ({"settings": {"api_key": f" {S} "}}, {"api_key": S}),
                ({"api_key": "a,b", "settings": {"api_key": ["b", "a"]}}, None),
                ({"allow": "10.0.0.0/8, 127.0.0.1", "settings": {"allow": ["127.0.0.1/32", "10.0.0.0/8"]}}, None),
                ({"settings": {"host": "127.0.0.1"}}, None),          # (the default it listens on anyway)
                ({"settings": {"api_key": "", "allow": [], "cors_origins": None, "host": ""}}, None),
                ({"cors_origins": ["http://a/"], "settings": {"cors_origins": ["http://a"]}}, None)]
        for cfg, given in same:
            self.assertIsNone(SS.connection_refusal(cfg, given), cfg)
        other = [({"api_key": "other", "settings": {"api_key": S}}, None),
                 ({"api_key": S, "settings": {"api_key": S}}, {"api_key": "flag"}),     # (the flag wins at a start)
                 ({"host": "0.0.0.0", "settings": {"host": "127.0.0.1"}}, None),
                 ({"allow": "10.0.0.0/8", "settings": {"allow": "not a network"}}, None),
                 ({"settings": {"host": 5}}, None)]
        for cfg, given in other:
            why = SS.connection_refusal(cfg, given)
            self.assertIsNotNone(why, cfg)
            self.assertNotIn(S, why)
        self.assertIn("a different API key", SS.connection_refusal(*other[0]))

    def test_a_config_without_such_a_key_says_nothing(self):
        for cfg in ({}, {"settings": None}, {"settings": {}}, {"api_key": "k", "host": "0.0.0.0"}, None, [],
                    {"settings": {"memory_mode": "dedicated", "turbo": {"available": True}}}):
            self.assertIsNone(SS.connection_refusal(cfg))
            self.assertIsNone(SS.unread_note(cfg, "batch"))
        self.assertIsNone(SS.unread_note({"api_key": "k", "port": 1}, "line"))
        self.assertIsNone(SS.unread_note({"settings": {"turbo": {"available": True}}}, "line"))


class Notes(unittest.TestCase):
    def test_keys_without_effect_one_line_for_the_qwen_engine(self):
        note = SS.unread_note({"settings": {"max_context": 81234, "rank_ceiling": 7, "memory_mode": "dedicated",
                                            "no_peer": True, "port": 9123}}, "batch")
        self.assertNotIn("\n", note)
        self.assertIn("3 settings without effect", note)
        self.assertIn("max_context (set it with --context)", note)
        self.assertIn('port (set it with --port or "port" at the top level of the config)', note)
        self.assertIn('rank_ceiling (set it with "rank_ceiling" at the top level of the config)', note)
        for absent in ("memory_mode", "no_peer", "81234", "9123"):
            self.assertNotIn(absent, note)

    def test_the_other_engines_read_only_turbo(self):
        for kind in ("line", "host"):
            note = SS.unread_note({"settings": {"memory_mode": "dedicated", "no_peer": True, "bogus": "v4lue",
                                                "turbo": {"available": True}}}, kind)
            self.assertIn("memory_mode (not used by this model)", note)
            self.assertIn("no_peer (not used by this model)", note)
            self.assertIn("bogus (not a setting Saguaro knows)", note)
            self.assertNotIn("turbo", note)
            self.assertNotIn("v4lue", note)
            self.assertIn("turbo (not a valid value)", SS.unread_note({"settings": {"turbo": {"available": "y"}}}, kind))
            self.assertIn("no effect", SS.unread_note({"settings": ["x"]}, kind))

    def test_a_connection_key_that_changes_nothing_is_named_and_a_refused_one_is_not_repeated(self):
        self.assertIn("api_key (set it with", SS.unread_note({"api_key": "k9", "settings": {"api_key": "k9"}}, "line"))
        self.assertIsNone(SS.unread_note({"settings": {"api_key": "k9"}}, "line"))

    def test_dead_switches(self):
        note = SS.dead_switch_note({"SAGUARO_HC_P40": "7731", "PATH": "/x"},
                                   {"env": {"SAGUARO_RAM_PRESSURE": "0", "SAGUARO_GDN_P40": "1"}}, "batch")
        self.assertNotIn("\n", note)
        self.assertIn('SAGUARO_HC_P40 (set "hc_p40" in the config\'s "settings" block instead)', note)
        self.assertIn("SAGUARO_RAM_PRESSURE (remove it)", note)
        self.assertNotIn("GDN_P40", note)                       # (still read: the engine's old-form shim)
        self.assertNotIn("7731", note)
        self.assertIn("SAGUARO_HC_P40 (remove it)", SS.dead_switch_note({"SAGUARO_HC_P40": "1"}, {}, "line"))
        self.assertIsNone(SS.dead_switch_note({"PATH": "/x", "SAGUARO_HC_P40": ""}, {"env": {"SAGUARO_X": "1"}}, "batch"))

    def test_the_dead_switches_are_21_that_nothing_reads(self):
        self.assertEqual(len(SS.DEAD_SWITCHES), 21)
        from serve.env_switches import SWITCHES               # (generated from the engines' reads)
        self.assertEqual(set(SS.DEAD_SWITCHES) & set(SWITCHES), set())
        shim = no_comments(READER_HPP.read_text(encoding="utf-8")).split("legacy_env_settings", 1)[1]
        shim = shim.split("inline bool load_settings_file", 1)[0]
        self.assertEqual(set(re.findall(r'upper_name\("(\w+)"\)', shim)), set(SS.CONVERTED_1313))

    def test_the_old_forms_note_names_no_key_nothing_reads(self):
        argv = ["server.py", "--port", "9000", "--api-key", "k", "--context", "1"]
        cfg = {"gpu": 0, "host": "0.0.0.0", "no_peer": True}
        self.assertIsNone(SS.deprecation_note(argv, None))
        self.assertIsNone(SS.deprecation_note(argv, cfg, driver="line"))
        note = SS.deprecation_note(argv, cfg, driver="batch")
        self.assertIn("1 old setting form still working", note)
        self.assertTrue(note.endswith(": no_peer -> settings.no_peer"))


class EmptyInTheBlock(unittest.TestCase):
    """An empty connection key in the block does not stop a server that is protected; a narrower host there does."""

    def test_empty(self):
        for cfg in ({"api_key": "k", "settings": {"api_key": ""}}, {"api_key": "k", "settings": {"api_key": None}},
                    {"allow": ["10.0.0.0/8"], "settings": {"allow": []}}):
            self.assertIsNone(SS.connection_refusal(cfg))
        for cfg in ({"host": "0.0.0.0", "settings": {"host": "127.0.0.1"}},
                    {"cors_origins": ["http://a.test"], "settings": {"cors_origins": []}}):
            self.assertIsNotNone(SS.connection_refusal(cfg))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    unittest.main()
