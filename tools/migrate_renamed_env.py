#!/usr/bin/env python3
"""tools/migrate_renamed_env.py - the renamed env switches move into the config's settings block (D-063,
GitHub #34), for the configs the stock `./saguaro.sh --update` migrates.

1.3.11 arrived with 18 env switches (the spec-pipe and P40 families) and 1.3.12/1.3.13 six more; 1.4 turned
every one of them into a `config/settings.toml` key and dropped the env read (the env ban, CFG-2 - the tables
in docs/UPGRADING-1.4.md).  1.4 ignores the old names, so a 1.3.x config still carrying `SAGUARO_SPEC_PIPE=1`
lost the switch silently (GitHub #34: the two-card layer split gave up -15..-29 % decode on the P40s).  This
migration is the fix: for every "env" key whose name is in the rename table, the value is converted to the
settings key's schema type ("1"/"0" -> true/false, an integer literal an int, a decimal a float, a choice
string as it stands) and written under the key in the config's "settings" block; the env entry goes.  An env
name 1.4 deleted with no setting (serve/server.py's DELETED_ENV_NAMES - pinned to its compiled default or
read nowhere) is dropped, reported: nothing reads it.  A value already set in the settings block wins: the
env entry goes and the line says so (the engine's reader lets the block's value stand over the env name -
settings_file.hpp's legacy_env_settings - and for the eighteen the env is dead anyway).  A value that is not
the schema's type, or is out of the key's range, STAYS in env and is reported - nothing is written on a guess
(the config would fail the schema's load check, CFG-1, if an invalid value went in).

The rename table is DERIVED, never hand-copied (the plan's rule): config/settings.toml is the schema's
source of truth and every converted entry's doc names the old switch ("was SAGUARO_X" / "was the
SAGUARO_X env switch" - the 24 entries of the two converted sections).  The table is {that name: the
settings key}, checked against the name the schema's own convention builds ("SAGUARO_" + the key's upper
form - the same rule settings_file.hpp's reader builds its shim names with) and against serve/env_switches.py
(the generated table of the names the engines still read: a derived name still read there is no rename, it
stays an env switch and is left out).  DELETED_ENV_NAMES is read from serve/server.py's source with ast
(literal_eval of the dict: the server module pulls the chat stack - jinja2 - which this tool must not need).

migrate() is pure (no file IO, nothing printed, the input config never touched).  saguaro.py's do_update
runs it per config BEFORE tools/migrate_live_config.py's pass (whose unknown-key report would otherwise
carry these names twice) and prints one line per key.  The CLI, in the migrate_env_names /
migrate_live_config precedent:

    python3 tools/migrate_renamed_env.py <config.json> ...        # the dry run: the fates + the diff
    python3 tools/migrate_renamed_env.py --write <config.json>    # the real run: .bak kept, file rewritten

    from migrate_renamed_env import migrate, changed, rename_table
    cfg2, changes = migrate(cfg)          # pure; changes = every key this migration acts on
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402  the schema: the types, ranges and choices a moved value is checked against
from serve.env_switches import SWITCHES  # noqa: E402  (generated: the names the engines still read)

BAK_SUFFIX = "pre-renamed-env"            # <config>.bak-<date>-pre-renamed-env (the migrate_live_config precedent's shape)
# every converted settings.toml entry's doc names the old switch it was ("was SAGUARO_X", "was the
# SAGUARO_X env switch"); the one regex that reads them all, never a hand-copied list
WAS_ENV = re.compile(r"\bwas (?:the )?(SAGUARO_[A-Z0-9_]+)\b")
SERVER_PY = ROOT / "serve" / "server.py"


class Change(NamedTuple):
    """One env key's fate: the action ("move" | "already" | "drop" | "keep"), the name as the config carries
    it, its value as a string, the settings key it moves to (or wins against, else ""), and the detail -
    the converted value's report form (move) or why the key stays / what it was pinned to (keep / drop)."""

    action: str
    key: str
    value: str
    target: str
    detail: str


def rename_table(root: Path | None = None) -> dict:
    """{old env name: the settings key} - the rename table, derived from config/settings.toml's own doc
    lines (no hand-copied list).  A derived name that is not "SAGUARO_" + the key's upper form, or that
    serve/env_switches.py still carries (the engines read it: no rename, the env switch stays), is left out."""
    base = ROOT if root is None else Path(root)
    schema = SS.load_schema(base / "config" / "settings.toml")
    out = {}
    for key, entry in schema.items():
        m = WAS_ENV.search(entry.get("doc") or "")
        if not m:
            continue
        name = m.group(1)
        if name != "SAGUARO_" + key.upper():      # (the convention settings_file.hpp's shim builds its names with:
            continue                              #  a doc naming any other form is prose, not this entry's old name)
        if name in SWITCHES:                      # (still read by the engines: not a rename, the env stays)
            continue
        out[name] = key
    return out


def deleted_names(root: Path | None = None) -> dict:
    """{deleted env name: the one-line reason} - the names 1.4 deleted with no setting (serve/server.py's
    DELETED_ENV_NAMES, read from the source with ast: importing the server module would pull the chat stack).
    Every name here is dead - the engines read none of them - and carries no settings key."""
    base = ROOT if root is None else Path(root)
    tree = ast.parse((base / "serve" / "server.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DELETED_ENV_NAMES"
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{SERVER_PY}: no DELETED_ENV_NAMES assignment found")


_SOURCES: tuple | None = None       # (the derived pair, once per process: see sources())


def sources() -> tuple:
    """(the rename table, the deleted names), derived ONCE per process: the two derivations read the repo's
    own sources - config/settings.toml and the 874 KB serve/server.py (ast) - together ~0.6 s (the review's
    F3: callers that migrate many configs, --update looping over every config one, paid that per config).
    migrate()'s table / deleted arguments still override."""
    global _SOURCES
    if _SOURCES is None:
        _SOURCES = (rename_table(), deleted_names())
    return _SOURCES


def _get_path(settings: dict, path: str):
    """The value at a settings block's dotted path, None when the path is absent (the block's own tables
    are read as they stand)."""
    node = settings
    for k in path.split("."):
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def _set_path(settings: dict, path: str, value) -> None:
    """The value at a settings block's dotted path (the block's own tables copied as needed by the caller -
    migrate deep-copies, so nothing of the original config is touched)."""
    keys = path.split(".")
    node = settings
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def _render(value) -> str:
    """A converted value as the report carries it: the bools as the JSON forms (true / false), the numbers
    as they are, a string word for word."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def coerce(text: str, entry: dict):
    """An env value as the settings key it moves to, checked against the schema entry: (ok, the converted
    value, the reason it is not one).  The plan's rule - the key's own type, "1"/"0" -> true/false - with
    the two ranges the schema carries and the choice strings' 1.3 forms: a value 1.3 read as "not 0" (a
    "1", "true", "on") is the 1.4 "on", a "0" (or empty) is the 1.4 "auto" where the key has one, else
    "off".  Anything else is not converted - the value stays in env, reported, never written on a guess."""
    types = entry.get("type")
    if isinstance(types, list) or types not in ("bool", "int", "float", "string"):
        return False, None, f"the settings key's type ({types!r}) has no env form"
    s = str(text).strip()
    if types == "bool":
        if s in ("1", "true", "True"):
            return True, True, ""
        if s in ("0", "false", "False"):
            return True, False, ""
        return False, None, f"not a bool (the 1.3 read took 1 / 0; {s!r} is neither)"
    if types == "int":
        try:
            n = int(s)
        except ValueError:
            return False, None, f"not an integer ({s!r})"
    elif types == "float":
        try:
            n = float(s)
        except ValueError:
            return False, None, f"not a number ({s!r})"
    else:
        n = s
    choices = entry.get("choices")
    if choices:
        low = s.lower()
        if low in choices:
            n = low
        elif low in ("1", "true", "on", "yes"):
            n = "on" if "on" in choices else choices[0]
        elif low in ("0", "false", "off", "no", ""):
            n = "auto" if "auto" in choices else ("off" if "off" in choices else choices[0])
        else:
            return False, None, f"not one of the key's values ({', '.join(choices)}; {s!r})"
    lo, hi = entry.get("min"), entry.get("max")
    if types in ("int", "float") and (lo is not None and n < lo or hi is not None and n > hi):
        return False, None, f"out of the key's range {lo}..{hi} ({s!r})"
    return True, n, ""


def _rewrite_start(cfg: dict, env: dict, settings: dict) -> dict:
    """The config as a rewrite starts: a copy of the input with the env block about to be edited (the
    input's own env untouched).  The settings block is migrate()'s own deep copy when the input carries
    one - the moves write into it and never into the input config's block (migrate() is pure on every
    env order); a config that carries none gains the block only when a move needs it."""
    new = dict(cfg)
    new["env"] = dict(env)
    if isinstance(cfg.get("settings"), dict):
        new["settings"] = settings
    return new


def migrate(cfg: dict, table: dict | None = None, deleted: dict | None = None) -> tuple[dict, list]:
    """The config migrated to the 1.4 form, and every key this migration acts on as [Change] in the
    config's own env order.  Pure - no file IO, nothing printed; the returned config is a new dict when a
    key moves or goes (the original is untouched), the same dict when nothing changed.  A key with no
    renamed home and no deleted-name record is left to tools/migrate_live_config.py's pass (its own
    report carries it); keys of neither kind carry no Change here."""
    if table is None or deleted is None:
        src_table, src_deleted = sources()
        table = src_table if table is None else table
        deleted = src_deleted if deleted is None else deleted
    env = cfg.get("env")
    if not isinstance(env, dict):
        return cfg, []
    schema = SS.load_schema()
    changes: list[Change] = []
    new = None                                     # (the rewritten config: made on the first move / drop)
    settings = copy.deepcopy(cfg.get("settings")) if isinstance(cfg.get("settings"), dict) else {}
    settings_ok = isinstance(cfg.get("settings"), dict) or cfg.get("settings") is None
    for key, value in env.items():
        name = str(key)
        text = "" if value is None else str(value)
        if name in table:
            target = table[name]
            entry = schema.get(target)
            if entry is None:                      # (defensive: the table's key vanished from the schema)
                changes.append(Change("keep", name, text, "", "the settings key is gone from the schema - kept"))
                continue
            if _get_path(settings if settings_ok else {}, target) is not None:
                if new is None:
                    new = _rewrite_start(cfg, env, settings)
                del new["env"][key]
                changes.append(Change("already", name, text, target,
                                      _render(_get_path(cfg["settings"], target))))
                continue
            ok, converted, why = coerce(text, entry)
            if not ok:
                changes.append(Change("keep", name, text, target, why + " - kept in env"))
                continue
            if not settings_ok:
                changes.append(Change("keep", name, text, target,
                                      "the config's settings block is not a table - kept in env"))
                continue
            if new is None:
                new = _rewrite_start(cfg, env, settings)
            # (the deep copy, attached whatever made the rewrite first: the move writes into it and only
            #  it - never into the input config's block (migrate() is pure), and the key exists even when
            #  a drop came first on a config with no settings block)
            new["settings"] = settings
            _set_path(new["settings"], target, converted)
            del new["env"][key]
            changes.append(Change("move", name, text, target, _render(converted)))
            continue
        if name in deleted:
            if new is None:
                new = _rewrite_start(cfg, env, settings)
            del new["env"][key]
            changes.append(Change("drop", name, text, "", deleted[name]))
    if new is None:
        return cfg, changes
    return new, changes


def changed(changes: list) -> bool:
    """Whether the migration rewrites the config: a key moved into settings, one already set there won
    (its env entry goes), or a deleted name dropped.  Keeps change nothing."""
    return any(c.action in ("move", "already", "drop") for c in changes)


def render_report(name: str, changes: list) -> str:
    """The config's fates as report lines (one per key, the config's own order) - what the dry run prints."""
    lines = [f"# migrate_renamed_env: {name}"]
    for c in changes:
        if c.action == "move":
            lines.append(f"move {c.key}={c.value}: settings.{c.target} = {c.detail}")
        elif c.action == "already":
            lines.append(f"already {c.key}={c.value}: settings.{c.target} = {c.detail} wins; the env entry goes")
        elif c.action == "drop":
            lines.append(f"drop {c.key}={c.value}: {c.detail} (no 1.4 setting)")
        else:
            lines.append(f"keep {c.key}={c.value}: {c.detail}")
    moved = sum(1 for c in changes if c.action == "move")
    already = sum(1 for c in changes if c.action == "already")
    dropped = sum(1 for c in changes if c.action == "drop")
    kept = sum(1 for c in changes if c.action == "keep")
    lines.append(f"# {len(changes)} key(s): {moved} moved, {already} already set, {dropped} dropped, {kept} kept")
    return "\n".join(lines)


def _diff(old: dict, new: dict) -> str:
    a = json.dumps(old, indent=1, sort_keys=False).splitlines()
    b = json.dumps(new, indent=1, sort_keys=False).splitlines()
    return "\n".join(difflib.unified_diff(a, b, fromfile="before", tofile="after", lineterm=""))


def _verify(path: Path, before: dict, after: dict, changes: list) -> list:
    """The rewrite checked by parsing both files (the migrate_live_config pattern): every moved / dropped
    key is gone from the env, every kept key stands with its value, the settings block carries every move,
    and everything outside env/settings is untouched."""
    problems = []
    old_env = before.get("env") if isinstance(before.get("env"), dict) else {}
    new_env = after.get("env") if isinstance(after.get("env"), dict) else {}
    new_settings = after.get("settings") if isinstance(after.get("settings"), dict) else {}
    for c in changes:
        if c.action in ("move", "already", "drop") and c.key in new_env:
            problems.append(f"{path.name}: {c.key} should be gone from the env, it is still there")
        if c.action == "keep" and (c.key not in new_env or new_env.get(c.key) != old_env.get(c.key)):
            problems.append(f"{path.name}: {c.key} should stand as it was, it does not")
        if c.action == "move" and _get_path(new_settings, c.target) is None:
            problems.append(f"{path.name}: settings.{c.target} should carry the moved value, it does not")
    outside_before = {k: v for k, v in before.items() if k not in ("env", "settings")}
    outside_after = {k: v for k, v in after.items() if k not in ("env", "settings")}
    if outside_before != outside_after:
        problems.append(f"{path.name}: something outside env/settings changed")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help="rewrite each changed config, keeping the old copy as <config>.bak-<date>-"
                         f"{BAK_SUFFIX}; the default prints the dry run (the fates and the diff)")
    ap.add_argument("configs", nargs="+", help="model config JSON files to migrate")
    a = ap.parse_args(argv)
    try:
        table, deleted = rename_table(), deleted_names()
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    rc = 0
    for name in a.configs:
        path = Path(name)
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            print(f"{path}: cannot read: {e}", file=sys.stderr)
            rc = 2
            continue
        new, changes = migrate(cfg, table, deleted)
        print(render_report(path.name, changes))
        if not changed(changes):
            print(f"{path.name}: nothing to do (already migrated, or no renamed / deleted env name)")
            continue
        diff = _diff(cfg, new)
        if diff:
            print(diff)
        if not a.write:
            print(f"{path.name}: the dry run - --write rewrites it, keeping the old copy as "
                  f"<config>.bak-<date>-{BAK_SUFFIX}")
            continue
        bak = path.with_name(path.name + f".bak-{time.strftime('%Y-%m-%d')}-{BAK_SUFFIX}")
        try:
            shutil.copy2(path, bak)
            path.write_text(json.dumps(new, indent=1), encoding="utf-8")
        except OSError as e:
            print(f"{path}: cannot write: {e}", file=sys.stderr)
            rc = 2
            continue
        problems = _verify(path, cfg, json.loads(path.read_text(encoding="utf-8")), changes)
        for p in problems:
            print(p, file=sys.stderr)
        if problems:
            rc = 1
            continue
        print(f"{path.name}: written (the old copy is kept as {bak.name})")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())