"""tools/settings_schema.py - the user-settings schema and its validator (PLAN-p2a item 2; SPEC CFG-1).

config/settings.toml is the schema: one entry per user setting, each with its type, default, range, the
rule id it serves and a one-line doc (item 1).  This module loads that schema and validates a model
config's "settings" block against it - the validator setup and server use (a plain stdlib module, no
serve/ or engine import, on the tools/ path both already carry: serve/server.py's insert, saguaro.py's and
setup.py's):

  * every unknown key is reported - a key the schema does not name, at any depth, with its dotted path;
  * type and range errors are reported with the key's path and the rule id the schema gives it;
  * no key is ever silently dropped: validate() reports every key it cannot accept, and resolve()
    refuses (SettingsError, carrying the problems) rather than resolving settings it did not validate.

The stop is the caller's (P3: config validity at load stops, setup offers the suggestion - CFG-1,
ERR-12); this module is the report.  No key seeded here may come from env (the schema's env markers): a
new setting goes to config/settings.toml, never to a SAGUARO_* env read (item 3's ban,
tools/check_env_ban.py).  WITHDRAWN keys (REMOVED_KEYS - force_config, Ken 12-17 p3-force UPDATE 1,
D-041: over-allocation is reported, never forced) are not refused: validate() does not report them and
resolve() drops them, so an old config naming one is otherwise ignored (UPDATE 1 item 5 - the engine's
reader warns about it once at load, settings_file.hpp).

Since 1.4 P6 (PLAN-p6-settings-complete) the file is COMPLETE - every user-facing knob the server and the
setup take today (the CLI flags of serve/server.py and saguaro.py, the config JSON keys) has its key here,
and each entry names the old flag / config key it replaces (`replaces`): the old form keeps working and is
mapped to the key (deprecated_forms).  A key is only read from the block where BLOCK_READERS below says so:
deprecation_note names a replacement for those alone, connection_refusal stops a start whose block sets who
can connect where nothing reads it, unread_note names every other key without effect.  And the docs table (docs/SETTINGS.md, tools/gen_settings_doc.py) is generated from the file.
Three entry additions came with that, each backwards compatible:
  * `replaces` - the old flag ("--port") / config JSON key ("gpu") the key replaces (a non-empty list);
  * `free = true` - a table whose subtables are the user's own (mcp_servers: any server name, Claude
    Desktop's shape): its keys are accepted as they are, never reported unknown;
  * `type` as a LIST of scalar types - a value of any one of them is valid (reasoning_effort: DeepSeek's
    1..100 budget or a named effort; the vision entry's "gpu": true/false or a card number);
and a table's FIELD may omit its `default` - an absent field stays absent (sampling's fields: a request
leaves them out and decides; vision's files: the setup writes them).  A top-level key still always carries
its default (the pin below): an absent user setting resolves to a value, as 1.3.10 behaviour.

Needs Python 3.11+ (tomllib).  CPU only, no engine, no GPU:

    python3 tools/settings_schema.py <config.json> ...   # a config's settings block; exit 1 on problems

    from settings_schema import load_schema, validate, validate_config, resolve, qfn_settings_args
    validate({"memory_mode": "dedicated"})                       # []
    validate_config(json.loads(Path(cfg).read_text()))           # the config's "settings" block
    resolve({"memory_mode": "dedicated"})                        # the effective settings, defaults filled
    qfn_settings_args(cfg, "config.json")                        # ["--settings-file", <absolute path>] (CFG-1)
    deprecation_note(sys.argv, cfg)                               # the ONE start line for old forms in use
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "config" / "settings.toml"

TYPES = ("bool", "int", "float", "string", "table", "array")
SCALARS = ("bool", "int", "float", "string")
ITEM_TYPES = ("bool", "int", "float", "string")
# the fields a [settings.x] entry holds itself; any other key inside it is a subtable (a field of it)
ENTRY_FIELDS = frozenset({"type", "default", "min", "max", "choices", "sentinel", "item_type", "env", "rule",
                          "doc", "replaces", "free"})

# Keys WITHDRAWN from the schema (Ken 12-17, p3-force UPDATE 1, D-041): force_config is gone -
# over-allocation is reported, never forced.  A config still naming one is not refused (UPDATE 1 item 5):
# validate() does not report it and resolve() drops it - an old config naming it gets one warning (the
# engine's reader, settings_file.hpp, warns at load) and is otherwise ignored.
REMOVED_KEYS = frozenset({"force_config"})

_NO_DEFAULT = object()


class Problem(NamedTuple):
    """One report: the key's dotted path from the settings root, what is wrong with it (unknown | type |
    range | value), the rule id the schema gives the key (None for an unknown key - it serves none), and
    the message."""

    key: str
    kind: str
    rule: str | None
    message: str

    def __str__(self) -> str:
        return f"{self.key}: {self.message}" + (f"  [{self.rule}]" if self.rule else "")


class SettingsError(ValueError):
    """resolve() on settings that do not pass validate(): the problems, every one reported, none dropped."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("invalid settings: " + "; ".join(str(p) for p in self.problems))


def _tn(value) -> str:
    return type(value).__name__


def load_schema(path=None) -> dict:
    """The schema file as a tree: {key: entry}, an entry's subtables under "fields" (empty for a leaf).
    Raises ValueError on a schema file that is not one: a wrong version, an entry without its type /
    rule / doc (a leaf also without its default), an unknown type, a leaf default that is not a value
    its type takes (nor its sentinel, where it has one), an inverted range, a table with a
    default of its own (a table's default is assembled from its fields')."""
    path = Path(path) if path is not None else SCHEMA_PATH
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{path}: cannot read the settings schema: {e}") from e
    where = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    version = data.get("schema")
    if version != 1:
        raise ValueError(f"{where}: unsupported settings schema version {version!r} (this validator reads schema = 1)")
    unexpected = sorted(set(data) - {"schema", "settings"})
    if unexpected:
        raise ValueError(f"{where}: unexpected top-level tables {unexpected} (expected 'settings')")
    root = data.get("settings")
    if not isinstance(root, dict):
        raise ValueError(f"{where}: no [settings] table")
    return {name: _entry(name, table, where) for name, table in sorted(root.items())}


def _type_of(name, own, where):
    """An entry's type: one of TYPES, or a list of scalar types (a union - any one of them is valid)."""
    t = own.get("type")
    if isinstance(t, list):
        if (not t or not all(isinstance(m, str) and m in SCALARS for m in t)
                or len(set(t)) != len(t)):
            raise ValueError(f"{where}: settings key {name!r}: type {t!r} - a union must be a non-empty list "
                             f"of distinct scalar types (one of {', '.join(SCALARS)})")
        return t
    if t not in TYPES:
        raise ValueError(f"{where}: settings key {name!r}: type {t!r} (one of {', '.join(TYPES)}, "
                         "or a list of scalar types)")
    return t


def _entry(name, table, where, top=True) -> dict:
    """One [settings.x] (or deeper) entry: its own fields checked, its subtables parsed.  A top-level leaf
    must carry its default (an absent user setting resolves to a value); a table's field may omit it (an
    absent field stays absent - the caller's own default applies)."""
    if not isinstance(table, dict):
        raise ValueError(f"{where}: settings key {name!r}: expected a table")
    own = {k: v for k, v in table.items() if k in ENTRY_FIELDS}
    children = {k: v for k, v in table.items() if k not in ENTRY_FIELDS}
    t = _type_of(name, own, where)
    union = isinstance(t, list)
    rule, doc = own.get("rule"), own.get("doc")
    if not isinstance(rule, str) or not rule.strip():
        raise ValueError(f"{where}: settings key {name!r}: no rule id (the spec rule the key serves)")
    if not isinstance(doc, str) or not doc.strip() or "\n" in doc.strip():
        raise ValueError(f"{where}: settings key {name!r}: doc must be a one-line string")
    env = own.get("env", False)
    if not isinstance(env, bool):
        raise ValueError(f"{where}: settings key {name!r}: env must be true or false")
    replaces = own.get("replaces")
    if replaces is not None and (not isinstance(replaces, list) or not replaces
                                 or not all(isinstance(r, str) and r.strip() for r in replaces)):
        raise ValueError(f"{where}: settings key {name!r}: replaces must be a non-empty list of the old "
                         "flags / config keys it replaces (\"--port\", \"gpu\")")
    free = own.get("free", False)
    if not isinstance(free, bool):
        raise ValueError(f"{where}: settings key {name!r}: free must be true or false")
    out = dict(own, env=env, fields={})
    if free:
        if union or t != "table":
            raise ValueError(f"{where}: settings key {name!r}: free belongs to a table")
        if children:
            raise ValueError(f"{where}: settings key {name!r}: a free table's subtables are the user's own - "
                             f"they are not schema entries; found {sorted(children)}")
        if "default" in own:
            raise ValueError(f"{where}: settings key {name!r}: a table has no default of its own "
                             "(its default is assembled from its fields')")
        out["free"] = True
        return out
    if t == "table":
        if "default" in own:
            raise ValueError(f"{where}: settings key {name!r}: a table has no default of its own "
                             "(its default is assembled from its fields')")
        for sub, subtable in children.items():
            if not isinstance(subtable, dict):
                raise ValueError(f"{where}: settings key {name!r}: subtable {sub!r} is not a table")
            out["fields"][sub] = _entry(f"{name}.{sub}", subtable, where, top=False)
        return out
    if children:
        raise ValueError(f"{where}: settings key {name!r} (type {t}) takes no subtables; found "
                         f"{sorted(children)} - make it a table")
    if top and "default" not in own:
        raise ValueError(f"{where}: settings key {name!r}: no default (the value an absent key resolves to)")
    lo, hi = own.get("min"), own.get("max")
    for bound in (lo, hi):
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, (int, float))):
            raise ValueError(f"{where}: settings key {name!r}: min/max must be numbers")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi < lo:
        raise ValueError(f"{where}: settings key {name!r}: max {hi} is below min {lo}")
    members = t if union else (t,)
    if union and (lo is not None or hi is not None) and not any(m in ("int", "float") for m in members):
        raise ValueError(f"{where}: settings key {name!r}: min/max belong to an int or float")
    choices = own.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or not choices or not all(isinstance(c, str) for c in choices):
            raise ValueError(f"{where}: settings key {name!r}: choices must be a non-empty list of strings")
        if union and "string" not in members:
            raise ValueError(f"{where}: settings key {name!r}: choices belong to a string")
    sentinel = own.get("sentinel")
    if sentinel is not None and not isinstance(sentinel, str):
        raise ValueError(f"{where}: settings key {name!r}: sentinel must be a string")
    if "default" in own:
        _check_default(name, own, where)
    if union:
        if "item_type" in own:
            raise ValueError(f"{where}: settings key {name!r}: item_type belongs to an array")
        return out
    if t == "array":
        if own.get("item_type") not in ITEM_TYPES:
            raise ValueError(f"{where}: settings key {name!r}: an array needs item_type "
                             f"(one of {', '.join(ITEM_TYPES)})")
    elif "item_type" in own:
        raise ValueError(f"{where}: settings key {name!r}: item_type belongs to an array")
    return out


def _check_default(name, own, where):
    """A leaf's default must be a value the key takes (NITS-141 p2a-settings-toml N2: load_schema
    checked a top-level leaf's default for presence, never its shape): one of its type's values
    within its range / choices - or, for a key with a sentinel, the sentinel itself (TOML has no
    null, so a default that means "unset" is written as the sentinel string, e.g.
    full_context_conversations' "parallel").  Same checks validate() applies to a user's value."""
    t, d = own["type"], own["default"]
    sentinel = own.get("sentinel")
    if sentinel is not None and d == sentinel:
        return
    lo, hi, choices = own.get("min"), own.get("max"), own.get("choices")
    if t == "array":
        it = own.get("item_type")
        if isinstance(d, list) and all(_matches(it, x, lo, hi, choices) for x in d):
            return
        raise ValueError(f"{where}: settings key {name!r}: default {d!r} is not an array of {it} "
                         f"within its range / choices")
    members = t if isinstance(t, list) else (t,)
    if any(_matches(m, d, lo, hi, choices) for m in members):
        return
    raise ValueError(f"{where}: settings key {name!r}: default {d!r} is not a "
                     f"{' or '.join(members)}"
                     + (f" or the sentinel {sentinel!r}" if sentinel is not None else ""))


def removed_keys_found(settings) -> list:
    """The withdrawn keys (REMOVED_KEYS) a settings dict still names, sorted - for a caller that wants to
    warn about them (UPDATE 1 item 5: one warning, otherwise ignored; the engine's reader warns at load,
    settings_file.hpp).  Not a problem and never a refusal: validate() skips them."""
    if not isinstance(settings, dict):
        return []
    return sorted(k for k in settings if k in REMOVED_KEYS)


def validate(settings, schema=None, prefix="") -> list:
    """Every problem in a settings dict against the schema, in key order: unknown keys, type errors,
    range errors (min/max, and an array's item bounds) and value errors (choices, a sentinel mismatch).
    Nothing is dropped and nothing is changed: a key the schema does not name is reported, and so is a
    key whose value it cannot take.  The withdrawn keys (REMOVED_KEYS) are the one exception - they are
    neither reported nor checked (UPDATE 1 item 5: ignored; resolve() drops them).  An empty dict is
    valid; a non-dict is one type problem."""
    schema = load_schema() if schema is None else schema
    if not isinstance(settings, dict):
        return [Problem(prefix or "<settings>", "type", None,
                        f"expected a settings table, got {_tn(settings)}")]
    problems = []
    for key in sorted(settings):
        if key in REMOVED_KEYS:
            continue                      # withdrawn: ignored, not reported (UPDATE 1 item 5)
        spec = schema.get(key)
        if spec is None:
            problems.append(Problem(f"{prefix}{key}", "unknown", None,
                                    "unknown setting - not in config/settings.toml "
                                    "(CFG-1: an unknown key stops the load)"))
        else:
            _check(f"{prefix}{key}", spec, settings[key], problems)
    return problems


def _check(path, spec, value, problems):
    t = spec["type"]
    sentinel = spec.get("sentinel")
    if sentinel is not None and isinstance(value, str):
        if value == sentinel:
            return
        expected = " or ".join(_member_desc(m, spec) for m in t) if isinstance(t, list) else t
        problems.append(Problem(path, "value", spec["rule"],
                                f"expected {expected} or the sentinel {sentinel!r}, got {value!r}"))
        return
    if isinstance(t, list):
        # a union: the value is valid when any one of the scalar types takes it (its range / choices with it)
        if any(_matches(m, value, spec.get("min"), spec.get("max"), spec.get("choices")) for m in t):
            return
        expected = " or ".join(_member_desc(m, spec) for m in t)
        problems.append(Problem(path, "type", spec["rule"], f"expected {expected}, got {_tn(value)}"))
        return
    if t == "table":
        if not isinstance(value, dict):
            problems.append(Problem(path, "type", spec["rule"], f"expected a table, got {_tn(value)}"))
            return
        if spec.get("free"):
            return                      # the subtables are the user's own (mcp_servers): never unknown, never checked
        for sub in sorted(value):
            field = spec["fields"].get(sub)
            if field is None:
                problems.append(Problem(f"{path}.{sub}", "unknown", None,
                                        "unknown setting - not in config/settings.toml "
                                        "(CFG-1: an unknown key stops the load)"))
            else:
                _check(f"{path}.{sub}", field, value[sub], problems)
        return
    if t == "array":
        if not isinstance(value, list):
            problems.append(Problem(path, "type", spec["rule"], f"expected an array, got {_tn(value)}"))
            return
        for i, item in enumerate(value):
            _scalar(f"{path}[{i}]", item, spec["item_type"], spec.get("min"), spec.get("max"),
                    spec.get("choices"), spec["rule"], problems)
        return
    _scalar(path, value, t, spec.get("min"), spec.get("max"), spec.get("choices"), spec["rule"], problems)


def _matches(member, value, lo, hi, choices) -> bool:
    """One union member's check: the value is of that scalar type, within its range / among its choices."""
    if member == "bool":
        return isinstance(value, bool)
    if member == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return False
    elif member == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
    elif member == "string":
        if not isinstance(value, str):
            return False
        if choices is not None and value not in choices:
            return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if lo is not None and value < lo:
            return False
        if hi is not None and value > hi:
            return False
    return True


def _member_desc(member, spec) -> str:
    """A union member as the error message words it: the type, with its range / choices when it carries any."""
    lo, hi = spec.get("min"), spec.get("max")
    if member in ("int", "float") and (lo is not None or hi is not None):
        return f"{member} in [{-float('inf') if lo is None else lo}, {float('inf') if hi is None else hi}]"
    if member == "string" and spec.get("choices") is not None:
        return f"string in {spec['choices']}"
    return member


def _scalar(path, value, t, lo, hi, choices, rule, problems):
    if t == "bool":
        if not isinstance(value, bool):
            problems.append(Problem(path, "type", rule, f"expected a bool, got {_tn(value)}"))
        return
    if t == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            problems.append(Problem(path, "type", rule, f"expected an int, got {_tn(value)}"))
            return
    elif t == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(Problem(path, "type", rule, f"expected a number, got {_tn(value)}"))
            return
    elif t == "string":
        if not isinstance(value, str):
            problems.append(Problem(path, "type", rule, f"expected a string, got {_tn(value)}"))
            return
        if choices is not None and value not in choices:
            problems.append(Problem(path, "value", rule,
                                    f"expected one of {choices}, got {value!r}"))
            return
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if lo is not None and value < lo:
            problems.append(Problem(path, "range", rule,
                                    f"expected at least {lo}, got {value}"))
        elif hi is not None and value > hi:
            problems.append(Problem(path, "range", rule,
                                    f"expected at most {hi}, got {value}"))


def resolve(settings, schema=None) -> dict:
    """The effective settings: the user's keys kept as they are (tables merged over the field defaults),
    every absent key filled with the schema's default - a table's default assembled from its fields'.
    A sentinel default (full_context_conversations' "parallel") stays the sentinel string: mapping it to
    the config's parallel count is the caller's (P3).  Settings that do not validate raise
    SettingsError carrying every problem - resolve never drops a key it cannot resolve."""
    schema = load_schema() if schema is None else schema
    problems = validate(settings, schema)
    if problems:
        raise SettingsError(problems)
    out = {}
    for key, spec in schema.items():
        if key in settings:
            out[key] = _merge(spec, settings[key])
        else:
            d = _default(spec)
            if d is not _NO_DEFAULT:
                out[key] = d
    return out


def _default(spec):
    if spec["type"] == "table":
        out = {}
        for name, field in spec["fields"].items():
            d = _default(field)
            if d is not _NO_DEFAULT:
                out[name] = d
        return out
    return spec.get("default", _NO_DEFAULT)


def _merge(spec, value):
    if spec["type"] != "table" or spec.get("free"):
        return value            # a free table's content is the user's own (mcp_servers): kept as it is
    out = {}
    for name, field in spec["fields"].items():
        if name in value:
            out[name] = _merge(field, value[name])
        else:
            d = _default(field)
            if d is not _NO_DEFAULT:
                out[name] = d
    return out


def defaults(schema=None) -> dict:
    """The effective settings with nothing set: the schema's defaults - every key seeded here keeps
    1.3.10 behaviour (shared, no caps, every conversation guaranteed, Turbo off, profiles honoured)."""
    return resolve({}, schema)


# ----------------------------------------------------------------------------------------- the mapping (1.4 P6)
#
# Every schema entry may name the old flag ("--port") / config JSON key ("gpu") it replaces (`replaces`).
# The old form keeps working exactly as today - nothing here changes a value - and a start that uses one whose
# settings key IS read from the block (BLOCK_READERS below) says so in ONE line naming that key
# (deprecation_note, wired into serve/server.py's main() and saguaro.py's main()).  Migrating a config's old keys into its "settings"
# block is the caller's (P6 item 10: the stock update migrates the live configs).

def _walk(schema, prefix=""):
    """Every entry of a schema as (dotted path, entry), parents before fields."""
    for key, entry in schema.items():
        yield f"{prefix}{key}", entry
        yield from _walk(entry["fields"], f"{prefix}{key}.")


def replaced_by(schema=None) -> dict:
    """{old form: the settings key's dotted path}: every entry's `replaces` - a "--flag" CLI flag or a
    config JSON key - mapped to the key that replaces it.  The mapping the deprecation note reads."""
    schema = load_schema() if schema is None else schema
    out = {}
    for path, entry in _walk(schema):
        for old in entry.get("replaces") or []:
            out[old] = path
    return out


def deprecated_flags(argv=None, schema=None) -> list:
    """The CLI flags with a settings key that a command line uses, as [(flag, key)], sorted by the flag: a
    token equal to the flag, or "--flag=value".  argv defaults to this process's (without the script name)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    out = [(old, key) for old, key in sorted(replaced_by(schema).items())
           if old.startswith("--") and any(tok == old or tok.startswith(old + "=") for tok in argv)]
    return out


def deprecated_keys(cfg=None, schema=None) -> list:
    """The old config JSON keys a config carries, as [(key, settings path)], sorted by the old key.  A
    config that is not a dict carries none."""
    if not isinstance(cfg, dict):
        return []
    return [(old, key) for old, key in sorted(replaced_by(schema).items())
            if not old.startswith("--") and old in cfg]


def deprecated_forms(argv=None, cfg=None, schema=None) -> list:
    """The old forms in use - flags and config keys together - as [(old, key)], flags first, each group
    sorted."""
    return deprecated_flags(argv, schema) + deprecated_keys(cfg, schema)


def deprecation_note(argv=None, cfg=None, schema=None, flags=True, driver=None) -> str | None:
    """The ONE start line for the old forms a start uses: every old flag / config key whose settings key is READ
    from the block for this engine (read_from_block), and that key.  An old form whose block key nothing reads is
    not named: the block does not replace it, the old form is the only one that works.  None when there are none.
    `driver` is serve/server.py's engine_kind(cfg); None (saguaro.py, before a config is picked) names only a key
    every engine reads.  `flags=False` skips the command line (serve/server.py passes it when saguaro.py spawned the
    server with --parent-pipe: the parent passes the flags, the user typed none).  Message only."""
    used = (deprecated_flags(argv, schema) if flags else []) + deprecated_keys(cfg, schema)
    used = [(old, key) for old, key in used if read_from_block(key, driver)]
    if not used:
        return None
    pairs = "; ".join(f"{old} -> settings.{key}" for old, key in used)
    return (f"[saguaro] {len(used)} old setting form{'s' if len(used) > 1 else ''} still working, replaced "
            f"by the config's \"settings\" block (config/settings.toml, docs/SETTINGS.md): {pairs}")


# ----------------------------------------------------------------------------------- who reads the block
#
# A key the schema knows is not a key something reads: most of them still have only their flag or their key at the
# top level of the config.  BLOCK_READERS is the ONE table of the keys that ARE read from a config's "settings"
# block, and by what.  tools/test_settings_readers.py finds the reads in the sources (the engine's C++, the Python
# functions that open the block) and fails when a reader comes or goes without this table following.
#
#   engine   saguaro-qfn (--settings-file; settings_file.hpp, generate.cpp, kernel_switches()'s readers)
#   profile  the Qwen driver's machine profile (tools/calibrate_driver/profile.py, from serve/qfn_engine.py)
#   setup    saguaro.py's setup of a Qwen model (no_peer_of)
#   server   serve/server.py for every engine (tools/turbo_registry.py)
#
# READER_DRIVERS: the engine kinds (serve/server.py's engine_kind) a reader runs for.  Only the Qwen engine opens the
# block; GLM, DeepSeek, MiniMax, Hy4, Ling, Inkling and ERNIE ("line") and the model host ("host") do not.
DRIVERS = ("batch", "line", "host", "mock")
READER_DRIVERS = {"engine": ("batch",), "profile": ("batch",), "setup": ("batch",), "server": DRIVERS}

# The 1.3.11 switches that became settings: their SAGUARO_<KEY> names are read no more (the six of 1.3.12 / 1.3.13
# keep theirs: settings_file.hpp's legacy_env_settings).
CONVERTED_1311 = ("spec_pipe", "spec_pipe_rows", "spec_pipe_chain", "spec_pipe_gate", "spec_pipe_copy",
                  "spec_pipe_copy_rows", "spec_pipe_adapt", "spec_pipe_rows_lo", "spec_pipe_gate_lo",
                  "hc_p40", "qkv_packed", "p40_shgate", "attn_p40", "p40_expert", "router_p40", "router_p40_dry",
                  "scores_p40", "topk_p40")
CONVERTED_1313 = ("dirty_cap_mb", "qsa_beside", "gdn_p40", "prefill_mmq_skip", "sm61_dense_mmq",
                  "sm61_dense_mmq_skip")

BLOCK_READERS = {
    **dict.fromkeys(("memory_mode", "oom_priority", "ram_cap_mib", "vram_cap_mib", "full_context_conversations",
                     *CONVERTED_1311, *CONVERTED_1313, "sm61_pattn_scores"), "engine"),
    "ignore_machine_profile": "profile",
    "no_peer": "setup",
    "turbo": "server",
}

# The keys about who can connect.  One of them set where nothing reads it must not start a server: it would run more
# open than its config says.
CONNECTION_KEYS = ("allow", "api_key", "cors_origins", "host")

EX_CONFIG = 78                  # the exit code of a start connection_refusal stops (sysexits.h's)
DEFAULT_HOST = "127.0.0.1"      # (serve/server.py's and saguaro.py's, when neither a flag nor the config names one)


def read_from_block(key, driver=None) -> bool:
    """Whether anything reads `key` from the "settings" block for this engine kind; driver None: for every kind."""
    drivers = READER_DRIVERS.get(BLOCK_READERS.get(key), ())
    return set(DRIVERS) <= set(drivers) if driver is None else driver in drivers


def where_to_set(key, schema=None) -> str:
    """The forms of `key` that work, as words: '--port or "port" at the top level of the config'; "" for none."""
    schema = load_schema() if schema is None else schema
    forms = (schema.get(key) or {}).get("replaces") or ()
    out = [f for f in forms if f.startswith("--")]
    top = [f'"{f}"' for f in forms if not f.startswith("--")]
    if top:
        out.append(" / ".join(top) + " at the top level of the config")
    return " or ".join(out)


def _connection_key(name) -> str | None:
    """The connection key a block's key means, however it is spelled ("api-key", "apiKey", "API_KEY"), else None."""
    bare = "".join(c for c in str(name).lower() if c.isalnum())
    return next((k for k in CONNECTION_KEYS if k.replace("_", "") == bare), None)


def _meaning(key, value):
    """A connection value in one comparable form: None for "not set" (the default).  Raises on a value that has none;
    the callers never show it."""
    if key == "host":
        if value is not None and not isinstance(value, str):
            raise ValueError
        return None if (value or "").strip() in ("", DEFAULT_HOST) else value.strip()
    if value is None or value == "" or value == [] or value == {}:
        return None
    items = value if isinstance(value, (list, tuple)) else [value] if isinstance(value, dict) else str(value).split(",")
    if key == "allow":
        import ipaddress
        return frozenset(ipaddress.ip_network(str(x).strip(), strict=False) for x in items if str(x).strip()) or None
    if key == "api_key":
        return frozenset(json.dumps(x, sort_keys=True) if isinstance(x, dict) else str(x).strip()
                         for x in items if not isinstance(x, str) or x.strip()) or None
    return frozenset(str(x).strip().rstrip("/") for x in items if str(x).strip()) or None


def _unread_connection_keys(cfg, given=None) -> list:
    """The connection keys in a config's block that nothing reads there, as [(name as written, key, same, unset)]:
    `same` - the start has the same setting from a flag or the config's top level, `unset` - it has none at all.
    `given`: the start's flags {"host": ..., "api_key": ..., "allow": ...}, which win over the config as they do in
    the server."""
    block = cfg.get("settings") if isinstance(cfg, dict) else None
    out = []
    for name in sorted(block, key=str) if isinstance(block, dict) else ():
        key = _connection_key(name)
        if key is None or read_from_block(key):
            continue
        effective = (given or {}).get(key) or cfg.get(key)
        try:
            now = _meaning(key, effective)
            meant = _meaning(key, block[name])
            # (no key / no networks in the block asks for no protection: a start that has some is not more open)
            same = meant == now or (meant is None and key in ("api_key", "allow"))
        except (TypeError, ValueError):
            now, same = effective, False            # (not a value this setting takes: never "the same")
        out.append((str(name), key, same, not now))
    return out


def refused_keys(cfg, given=None) -> list:
    """The block's keys connection_refusal stops at, as written."""
    return [name for name, _key, same, _unset in _unread_connection_keys(cfg, given) if not same]


def connection_refusal(cfg, given=None, schema=None) -> str | None:
    """Why a server must not start from this config, else None: its "settings" block names a key about who can connect,
    nothing reads it there, and the start does not have the same setting from a flag or the config's top level.  The
    text names the keys, what the server would do without them and where to set them - never a value."""
    would = {"api_key": ("the server would run without an API key", "the server would use a different API key"),
             "host": (f"the server would listen on {DEFAULT_HOST}, this computer only",
                      "the server would listen on a different address"),
             "allow": ("the server would answer clients from every network that reaches it",
                       "the server would use a different list of networks"),
             "cors_origins": ("the server would allow no other web pages",
                              "the server would use a different list of web pages")}
    bad = [(name, key, unset) for name, key, same, unset in _unread_connection_keys(cfg, given) if not same]
    if not bad:
        return None
    said = "; ".join(f'"{name}" ({would[key][0 if unset else 1]}; set it with {where_to_set(key, schema)})'
                     for name, key, unset in bad)
    return (f"the config's \"settings\" block sets who can connect, but this is not read from there: {said}. "
            f"Set {'it' if len(bad) == 1 else 'them'} that way and take {'it' if len(bad) == 1 else 'them'} "
            "out of the \"settings\" block")


def unread_note(cfg, driver, given=None, schema=None) -> str | None:
    """The ONE start line for the keys in a config's "settings" block that have no effect with this engine kind, and
    where to set each; None when every key is read.  The keys connection_refusal stops at are not repeated.  The Qwen
    engine's load stops at an unknown key or a wrong value by itself (qfn_settings_args); no other engine checks the
    block, so for those this line names them too.  Keys only, never a value."""
    block = cfg.get("settings") if isinstance(cfg, dict) else None
    if block is None or (driver == "batch" and not isinstance(block, dict)):
        return None
    head = "[saguaro] the config's \"settings\" block"
    if not isinstance(block, dict):
        return f"{head} is not a table of settings: it has no effect"
    schema = load_schema() if schema is None else schema
    refused = set(refused_keys(cfg, given))
    said = []
    for name in sorted(block, key=str):
        if name in refused:
            continue
        if name not in schema:
            if driver != "batch":
                said.append(f"{name} (not a setting Saguaro knows)")
        elif not read_from_block(name, driver):
            where = where_to_set(name, schema) if name not in BLOCK_READERS else ""
            said.append(f"{name} ({'set it with ' + where if where else 'not used by this model'})")
        elif driver != "batch" and validate({name: block[name]}, schema):
            said.append(f"{name} (not a valid value)")
    if not said:
        return None
    return f"{head} has {len(said)} setting{'s' if len(said) > 1 else ''} without effect: " + "; ".join(said)


# Environment names 1.4 stopped reading without a word: the 18 switches above, and three with no successor.
DEAD_SWITCHES = {**{"SAGUARO_" + k.upper(): k for k in CONVERTED_1311},
                 **{"SAGUARO_" + k: None for k in ("ELASTIC_SLOTS_MIB", "RAM_PRESSURE", "VRAM_GIVEWAY")}}


def dead_switch_note(environ, cfg, driver) -> str | None:
    """The ONE start line for the DEAD_SWITCHES set in the environment or the config's "env": they are ignored, and
    what to use instead; None when none is set.  Names only, never a value."""
    env = cfg.get("env") if isinstance(cfg, dict) else None
    env = env if isinstance(env, dict) else {}
    on = [k for k in DEAD_SWITCHES if str(environ.get(k) or "") != "" or str(env.get(k, "")) != ""]
    if not on:
        return None
    said = [f"{k} (set \"{DEAD_SWITCHES[k]}\" in the config's \"settings\" block instead)"
            if DEAD_SWITCHES[k] and read_from_block(DEAD_SWITCHES[k], driver) else f"{k} (remove it)" for k in on]
    return (f"[saguaro] {len(on)} switch{'es' if len(on) > 1 else ''} set in the environment or the config's \"env\" "
            "without effect, not read any more: " + "; ".join(said))


def validate_config(cfg, schema=None) -> list:
    """A model config's "settings" block as problems (each key prefixed "settings.").  A config without
    a settings block is valid; a block that is not a table, or a config that is not an object, is one
    type problem."""
    schema = load_schema() if schema is None else schema
    if not isinstance(cfg, dict):
        return [Problem("<config>", "type", None, f"expected a config object, got {_tn(cfg)}")]
    block = cfg.get("settings")
    if block is None:
        return []
    if not isinstance(block, dict):
        return [Problem("settings", "type", None, f"expected a settings table, got {_tn(block)}")]
    return validate(block, schema, prefix="settings.")


def qfn_settings_args(cfg, config_path) -> list:
    """The engine argv that carries a config's "settings" block (CFG-1) - the ONE implementation, shared by the
    server's QFN start (serve/server.py's qfn_settings_args, which stops a load as ConfigInvalid on a problem)
    and every tool that starts the engine from a config (tools/qfn/kl.py and speed.py, the calibrate driver,
    saguaro.py's --bench, tools/maya_bench.py's A/B builder): a key in the block never reaches the engine
    unless the run carries this (GitHub #33 - the KL runs measured the block's switches OFF without it).
    The block is validated first - SettingsError carrying every problem when it does not pass - and then the
    engine gets the config's PATH, never the values (the settings are config-file only - CFG-1 - and a path on
    argv is not the value; force_config is withdrawn - Ken 12-17, UPDATE 1, D-041): --settings-file <absolute
    path of the model config>, and the engine reads only the "settings" block itself
    (engines/qfn/include/saguaro_qfn/core/settings_file.hpp).  A config without the block is valid (every 1.3.10
    config passes) and still carries the flag - the engine's reader defaults the block, so the feature-off path
    is the behaviour it has always had."""
    problems = validate_config(cfg)
    if problems:
        raise SettingsError(problems)
    resolve(cfg.get("settings") or {})   # (belt: resolve refuses what validate refuses)
    return ["--settings-file", os.path.abspath(str(config_path))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--schema", default=None, help="the settings schema (default config/settings.toml)")
    ap.add_argument("configs", nargs="+", help="model config JSON files whose \"settings\" block to validate")
    a = ap.parse_args(argv)
    try:
        schema = load_schema(a.schema)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    rc = 0
    for name in a.configs:
        try:
            cfg = json.loads(Path(name).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            print(f"{name}: cannot read: {e}", file=sys.stderr)
            rc = 2
            continue
        for p in validate_config(cfg, schema):
            print(f"{name}: {p}")
            rc = 1
        if why := connection_refusal(cfg, schema=schema):
            print(f"{name}: {why}")
            rc = 1
        # (the keys no engine reads from the block: "batch" has every reader.  Said, not a problem: it starts)
        if note := unread_note(cfg, "batch", schema=schema):
            print(f"{name}: {note.removeprefix('[saguaro] ')}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())