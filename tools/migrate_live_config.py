#!/usr/bin/env python3
"""tools/migrate_live_config.py - the live-config migration (1.4 P6 item 10; ref/PLAN-migration.md P6:
"Live configs migrated by the stock update; no overrides in production configs"; ARCH 4's layer 4:
"Overrides: registered, expiring, printed; none in production configs").

The stock `./saguaro.sh --update` migrates every installed 1.3.x model config (the JSON files under the
install: their args + env blocks) to the 1.4 form.  This module is the migration; saguaro.py's do_update
calls it per config (the stock update path), and tools/check_production_configs.py is the gate check that
fails when a production config still carries an override the tuning table already gives.

What it does to a config's "env" block, per key:

  * a switch the TUNING table already gives ON THIS CONFIG'S CARDS - every card the config runs on has a
    [[row]] with the name and the config's value, and that row's off switch is not off (the engine's own
    reading of it, nv_defaults.cpp's off(): any value whose first character is 0 - "0" / "00" alike) in
    the config's env or in the machine's env the engine would read - is DROPPED.
    Another card family's row gives this machine nothing (GitHub #34: a P40 lost SAGUARO_MMQ_DIRECT=1, which
    only the sm_75 row carries); cards nobody can name here keep every key (config_archs).  Safe today and tomorrow: the engines inject the compiled tables
    themselves (engines/qfn/src/core/nv_defaults.cpp's nv_default_env and arch_defaults.cpp's
    apply_arch_defaults, both setenv(..., 0) - "the user's setting wins, whatever it is"), so a config key
    carrying the table's own value changes nothing when it goes; P3's resolver and P6's kernel registry
    (items 3, 6) consume the same rows.  A switch whose value DIFFERS from the row's default is KEPT and
    reported - it is an override of a tested default, the operator's call (the gate check notes it).
  * a switch with a SETTINGS home moves to the config's "settings" block.  The home table
    (SETTINGS_HOME below) is EMPTY today, and that is the honest state of this tree: config/settings.toml
    seeds no key from env (every entry says env = false - CTX-7; PLAN-p2a item 3), no SAGUARO_* name is
    read as a settings alias anywhere in the tree, and the classification of the ~2,424 names is
    PLAN-p6-names-classify's (item 5 - not merged here; its behaviour-changing deletions wait for Ken).
    The mechanism is implemented and pinned by tools/test_migrate_live_config.py (a synthetic entry moves,
    the env key goes, the settings block carries the value); the table seeds when item 5's classification
    lands, and a moved key's runtime reader is P3's (the settings block is not the run-time source yet -
    serve/models.py's settings_of reads args and env).
  * an UNKNOWN switch - no tuning row, no settings home - is KEPT AND REPORTED.  Nothing is deleted on a
    guess: the plan's "unknown ones are kept AND reported".

The off switches (a row's `off_switch`, e.g. SAGUARO_SM75_STACK) are NOT row values: a config carrying one
with its default state is kept and reported like any unknown key (the plan drops "when they equal the
tuning row's default" - the row's values, nothing wider).  A row whose off switch is OFF gives nothing: the
engine reads the switch from the process environment (nv_defaults.cpp's off() - any value whose first
character is 0, "0" / "00" alike), the config's env overriding the machine's (serve/server.py's child_env),
so the check reads the config's env first and the machine's where the config says nothing - the machine's
env is os.environ where this runs, what --update and the gate check pass in.  A name the config's own cards
are given DIFFERENT defaults for is ambiguous: kept and reported, never dropped (today none is - the 42
names of tuning/qfn.toml carry one value each; the other families' rows carry none of these names:
glimmer's 3 rows are card-conditional (`when`) with class-keyed names of their own, ds4's 3 are empty, and
the other five families carry no rows).

The Turbo note (the 1.3.x page button's record - serve/models.py's turbo_enable writes the config's
"turbo", turbo_on / turbo_info / turbo_disable read it) is kept and reported untouched.  The 1.4 form is
settings.turbo {available, level} (D-034: "mortar GLM Maya-L: drop 3") - P6 item 8's registry IS in this
tree now (tools/turbo_registry.py; the migration's KNOWN_SETTINGS below records the key), and --update
writes the declaration with the registry's own migration (migrate_turbo_config) running beside this one;
this migration never writes or rewrites it.  The note stays because it is the live button's undo record
(turbo_disable reads it) and the engine still reads the lever env the note records - the note records the
levers, not a drop count, and the level's derivation is the registry's.  The fixture
tests/fixtures/live_configs/mortar-glm-turbo.json pins the keep-and-report.

A dry run (the default) prints every key's fate and the JSON diff; --write rewrites each changed config,
keeping the old copy as <config>.bak-<date>-pre-live-config (the migrate_qwen4_spec_min_p /
migrate_env_names precedent) and verifying the rewrite by parsing both files: every dropped key is gone,
every kept key stands with its value, everything outside "env" / "settings" is untouched.  Idempotent: a
migrated config has nothing to do.  Values compare numerically when both sides are numbers (the TOML rows
carry ints - "the C++ carries them as strings; TOML carries them as ints - the test converts",
tuning/qfn.toml's own note - and a config's env carries strings).

Needs Python 3.11+ (tomllib).  CPU only, no engine, no GPU:

    python3 tools/migrate_live_config.py <config.json> ...        # the dry run: the fates + the diff
    python3 tools/migrate_live_config.py --write <config.json>    # the real run: .bak kept, file rewritten

    from migrate_live_config import migrate, changed, tuning_defaults
    cfg2, changes = migrate(cfg)          # pure: no file IO; changes = every key's fate
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
TUNING_DIR = ROOT / "tuning"
BAK_SUFFIX = "pre-live-config"          # <config>.bak-<date>-pre-live-config (the spec-min-p precedent's shape)

# The env switches with a settings home, as {switch: the settings key's dotted path}.  EMPTY today, on
# purpose (the module docstring's second bullet): config/settings.toml seeds no key from env (env = false
# for every entry, CTX-7), nothing reads a SAGUARO_* name as a settings alias, and the classification of
# the names is PLAN-p6-names-classify's (P6 item 5, not merged here).  The mechanism below is what seeds:
# an entry moves the switch's value into the config's "settings" block (coerced to the schema's scalar
# type - "true"/"false" a bool, an integer literal an int, a decimal a float, else the string) and takes
# the env key out.  A moved key's runtime reader is P3's; until then the schema is the record (and the
# validator, tools/settings_schema.py, checks the block).
SETTINGS_HOME: dict[str, str] = {}

# The 1.4 config keys this migration KNOWS about beyond the env block's homes, as {settings key: what it
# is}.  P6 item 8's Turbo declaration - settings.turbo {available, level} (D-034: "mortar GLM Maya-L:
# drop 3") - landed in this tree with the Turbo registry (tools/turbo_registry.py): the stock update
# writes the declaration with the registry's own migration (migrate_turbo_config) running beside this
# one, and the registry's reads (available / level_of / resolve) are its runtime.  This migration never
# writes or rewrites a known declaration: a config carrying one has had its Turbo migrated, and the 1.3.x
# note beside it stays as the page button's undo record (serve/models.py's turbo_disable reads it).  The
# table is the migration's record of the 1.4 form's keys - item 5's classification seeds SETTINGS_HOME,
# not this, and a known key here is never dropped or moved on a guess.
KNOWN_SETTINGS: dict[str, str] = {
    "turbo": "settings.turbo {available, level} - item 8's declaration (D-034), read by tools/turbo_registry.py",
}


class Change(NamedTuple):
    """One config key's fate: the action ("drop" | "move" | "keep"), the key as the config carries it,
    its value as a string, and the one-line reason (the home it has, or why it stays)."""

    action: str
    key: str
    value: str
    reason: str

    def short_reason(self) -> str:
        """The fate in a few words, for --update's one report line per config (saguaro.py's do_update):
        the reason's first clause - "no home yet", "an override of the tuning default 2", the settings
        path a move went to."""
        return self.reason.split(" - ")[0].split(" (")[0]


class TuningDefault(NamedTuple):
    """A tuning row value: the one default every row giving the name carries (None when the rows disagree
    - ambiguous, never dropped), and the rows' cites as "tuning/<file>.toml <arch> row" strings."""

    value: str | None
    where: list
    rows: tuple = ()     # ((arch, value, off_switch, cite), ...): the rows an engine applies by the card alone


def _canonical(value) -> str:
    """A TOML value as the string the report and the comparison carry: the rows' ints and floats ("the C++
    carries them as strings; TOML carries them as ints - the test converts", tuning/qfn.toml's own note)
    become their plain number - 1 and 1.0 the same "1" - and anything else its str."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else str(value)
    return str(value)


def tuning_defaults(tuning_dir: Path | None = None) -> dict[str, TuningDefault]:
    """The tuning table's names and defaults: {name: TuningDefault} over every [[row]] value of every
    tuning/*.toml.  A name the rows give one value for carries it (as a string); a name the rows give
    different values for carries None (ambiguous).  Rows without values (ds4's 3 today) contribute
    nothing."""
    directory = TUNING_DIR if tuning_dir is None else Path(tuning_dir)
    found: dict[str, set] = {}
    where: dict[str, list] = {}
    rows: dict[str, list] = {}
    for path in sorted(directory.glob("*.toml")):
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{path}: cannot read the tuning table: {e}") from e
        for row in data.get("row") or []:
            for name, value in (row.get("values") or {}).items():
                found.setdefault(name, set()).add(_canonical(value))
                cite = f"tuning/{path.name} {row.get('arch') or '?'} row"
                where.setdefault(name, []).append(cite)
                if not row.get("when"):      # (a row with a condition of its own does not follow from the card)
                    rows.setdefault(name, []).extend((arch, _canonical(value), row.get("off_switch") or "", cite)
                                                     for arch in str(row.get("arch") or "").split("/") if arch)
    out = {}
    for name, values in found.items():
        out[name] = TuningDefault(None if len(values) > 1 else next(iter(values)), where[name],
                                  tuple(rows.get(name, ())))
    return out


def config_archs(cfg: dict) -> frozenset | None:
    """The architectures of the cards a config runs on, as the rows name them ("sm_61", "gfx1201"): its "gpu"
    numbers, all of the machine's when it names none.  Empty on Metal (no rows); None when they are not known."""
    backend = str(cfg.get("backend") or "cuda").lower()
    if backend == "metal":
        return frozenset()
    if backend not in ("cuda", "hip"):
        return None
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:   # (run as a script: only tools/ is on it)
        sys.path.insert(0, root)
    import setup
    found = {g["index"]: g["arch"] if backend == "hip" else f"sm_{g['arch']}"
             for g in (setup.amd_gpus() if backend == "hip" else setup.gpus())}
    g = cfg.get("gpu")
    items = g if isinstance(g, (list, tuple)) else str(g if g is not None else "").split(",")
    try:
        named = [int(str(x).strip()) for x in items if str(x).strip() != ""] or list(found)
    except ValueError:
        return None
    if not named or any(i not in found for i in named):
        return None
    return frozenset(found[i] for i in named)


def _switch_off(value) -> bool:
    """A row's off switch as the ENGINE reads it (nv_defaults.cpp's off(): any value whose first
    character is '0' - "0", "00" and "0x" all off; the migration's exact "0" would drop a row the
    engine considers off, and a leading space is not off to either).  None (the name is not set) is
    not off."""
    return "" if value is None else str(value)[:1] == "0"


def card_default(default: TuningDefault, archs, env: dict, machine_env: dict | None = None) -> tuple | None:
    """(value, cites) of the default EVERY one of `archs` gets from its own row, None when one gets none, when
    they differ, or when the row's off switch is off (the engine's own reading of it).  The engine reads
    the switch from the process environment, the config's env overriding the machine's (serve/server.py's
    child_env), so the switch is read from the config's env where it is set and from `machine_env`
    (os.environ where this runs) where it is not; None: the config's env alone."""
    values, cites = set(), []
    for arch in sorted(archs or ()):
        row = next((r for r in default.rows if r[0] == arch), None)
        if row is None:
            return None
        sw = row[2]
        if sw:
            seen = env.get(sw) if sw in env else (machine_env.get(sw) if machine_env is not None else None)
            if _switch_off(seen):
                return None
        values.add(row[1])
        if row[3] not in cites:
            cites.append(row[3])
    return (next(iter(values)), cites) if len(values) == 1 else None


def tuning_fate(text: str, default: TuningDefault, archs, env: dict, machine_env: dict | None = None) -> tuple[str, str]:
    """A tuning name's fate on these cards: ("given" / "override" / "none", the reason in words)."""
    given = card_default(default, archs, env, machine_env)
    if given is not None:
        value, cites = given
        if _same(text, value):
            return "given", f"the tuning table already gives it ({', '.join(cites)}: {value})"
        return "override", f"an override of the tuning default {value} ({', '.join(cites)})"
    rows = ", ".join(default.where)
    if archs is None:
        return "none", f"this config's cards are not known here - a tuning name ({rows})"
    if not archs:
        return "none", f"no default without a CUDA or HIP card - a tuning name ({rows})"
    return "none", f"no single default on this config's cards - {', '.join(sorted(archs))}; the name is in {rows}"


def _same(config_value: str, tuning_value: str) -> bool:
    """A config's env value against a tuning row's default: equal word for word (stripped), or equal as
    numbers - the rows carry ints and floats, the config's env carries strings ("1" against 1)."""
    a, b = str(config_value).strip(), str(tuning_value).strip()
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def _coerce(value: str):
    """An env string as the settings schema's scalar it looks like (a moved value's JSON form): bool, int,
    float, else the string.  The schema types the key when SETTINGS_HOME seeds (item 5's classification);
    until then the literal's own shape is the best reading."""
    s = str(value).strip()
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _home(name: str, defaults: dict) -> tuple | None:
    """The key's home: ("tuning", TuningDefault) when a tuning row gives the name, ("settings", key) when
    SETTINGS_HOME does, None when no home does (unknown - kept and reported)."""
    if name in SETTINGS_HOME:
        return ("settings", SETTINGS_HOME[name])
    if name in defaults:
        return ("tuning", defaults[name])
    return None


def _set_path(settings: dict, path: str, value) -> None:
    """The value at a settings block's dotted path (the block's own tables copied as needed by the caller -
    migrate deep-copies, so nothing of the original config is touched)."""
    keys = path.split(".")
    node = settings
    for k in keys[:-1]:
        if k not in node:
            node[k] = {}
        if not isinstance(node[k], dict):
            raise ValueError(f"settings.{path}: {k} is not a table, cannot carry the key")
        node = node[k]
    node[keys[-1]] = value


def migrate(cfg: dict, defaults: dict | None = None, archs=None, machine_env: dict | None = None) -> tuple[dict, list]:
    """The config migrated to the 1.4 form, and every key's fate as [Change] in the config's own order.
    `archs`: the config's cards (config_archs); None = not known, every tuning name is kept.
    `machine_env`: the process environment the engine would read a row's off switch from (os.environ
    where --update and the CLI run); None = the config's env alone.
    Pure - no file IO, nothing printed.  The returned config is a new dict when a key is dropped or moved
    (the original is untouched); the same dict when nothing changed.  A config without an "env" block has
    nothing to migrate; the "turbo" note, when one is there, is reported kept (item 8's registry is in this
    tree and writes settings.turbo with its own migration beside this one - the module docstring's Turbo
    paragraph)."""
    defaults = tuning_defaults() if defaults is None else defaults
    changes: list[Change] = []
    env = cfg.get("env")
    if not isinstance(env, dict):
        env = {}
    new = None                                     # (the rewritten config: made on the first drop / move)
    for key, value in env.items():
        name = str(key)
        text = "" if value is None else str(value)
        # (the --update path renames the engine prefixes before this runs (migrate_engine_env_names, in
        #  do_update); the MAYA_/STRATA_ rename (migrate_env_names) runs at server start, in
        #  server_command, not in --update; standalone, a bare key's SAGUARO_ twin is the name the homes know)
        candidates = (name,) if name.startswith("SAGUARO_") else (name, "SAGUARO_" + name)
        home = None
        for candidate in candidates:
            home = _home(candidate, defaults)
            if home is not None:
                break
        if home is None:
            changes.append(Change("keep", name, text,
                                  "no home yet - not a tuning row value, no settings key "
                                  "(PLAN-p6-names-classify owns the names)"))
            continue
        kind, detail = home
        if kind == "settings":
            # (the block the moves have made so far - not the config's own settings again: a second moved key
            #  would otherwise drop the first one's value, p6-live-config-migrate M1)
            base = new.get("settings") if new is not None else cfg.get("settings")
            block = copy.deepcopy(base) if isinstance(base, dict) else {}
            try:
                _set_path(block, detail, _coerce(text))
            except ValueError as e:                       # (a home that cannot hold the value: the key stays)
                changes.append(Change("keep", name, text, f"{e} - kept"))
                continue
            if new is None:
                new = dict(cfg)
                new["env"] = dict(env)
            new["settings"] = block
            del new["env"][key]
            changes.append(Change("move", name, text, f"settings.{detail} now carries it"))
            continue
        fate, why = tuning_fate(text, detail, archs, env, machine_env)
        if fate == "given":
            if new is None:
                new = dict(cfg)
                new["env"] = dict(env)
            del new["env"][key]
            changes.append(Change("drop", name, text, why))
            continue
        changes.append(Change("keep", name, text, f"{why} - kept"
                              + (": the operator's call; the gate check notes it" if fate == "override" else "")))
    if isinstance(cfg.get("turbo"), dict):
        changes.append(Change("keep", "turbo", "",
                              "the 1.3.x Turbo note stays as the button's undo record (turbo_disable reads "
                              "it) - item 8's registry is in this tree and writes settings.turbo "
                              "{available, level} with its own migration beside this one; the note and its "
                              "applied env stay, untouched"))
    if new is None:
        return cfg, changes
    return new, changes


def changed(changes: list) -> bool:
    """Whether the migration rewrites the config: a key dropped or moved.  Keeps (unknown keys, overrides,
    the Turbo note) are reported and change nothing."""
    return any(c.action in ("drop", "move") for c in changes)


def render_report(name: str, changes: list) -> str:
    """The config's fates as report lines (one per key, the config's own order) - what the dry run prints
    and what the fixtures pin (tests/fixtures/live_configs/<name>.report.txt)."""
    lines = [f"# migrate_live_config: {name}"]
    for c in changes:
        lines.append(f"{c.action} {c.key}={c.value}: {c.reason}" if c.value else f"{c.action} {c.key}: {c.reason}")
    dropped = sum(1 for c in changes if c.action == "drop")
    moved = sum(1 for c in changes if c.action == "move")
    kept = sum(1 for c in changes if c.action == "keep")
    lines.append(f"# {len(changes)} key(s): {dropped} dropped, {moved} moved, {kept} kept")
    return "\n".join(lines)


def _diff(old: dict, new: dict) -> str:
    a = json.dumps(old, indent=1, sort_keys=False).splitlines()
    b = json.dumps(new, indent=1, sort_keys=False).splitlines()
    return "\n".join(difflib.unified_diff(a, b, fromfile="before", tofile="after", lineterm=""))


def _verify(path: Path, before: dict, after: dict, changes: list) -> list:
    """The rewrite checked by parsing both files (the migrate_env_names pattern): every dropped / moved
    key is gone from the env, every moved key's value stands at its settings path, every kept key stands
    with its value, the rest of the config is untouched."""
    problems = []
    old_env = before.get("env") if isinstance(before.get("env"), dict) else {}
    new_env = after.get("env") if isinstance(after.get("env"), dict) else {}
    settings = after.get("settings") if isinstance(after.get("settings"), dict) else {}
    for c in changes:
        if c.key == "turbo":
            continue                                 # (the note: reported, never touched)
        if c.action in ("drop", "move") and c.key in new_env:
            problems.append(f"{path.name}: {c.key} should be gone from the env, it is still there")
        if c.action == "keep" and (c.key not in new_env or new_env.get(c.key) != old_env.get(c.key)):
            problems.append(f"{path.name}: {c.key} should stand as it was, it does not")
        if c.action == "move":
            home = None
            for candidate in ((c.key,) if c.key.startswith("SAGUARO_") else (c.key, "SAGUARO_" + c.key)):
                if candidate in SETTINGS_HOME:
                    home = SETTINGS_HOME[candidate]
                    break
            if home is None:
                problems.append(f"{path.name}: {c.key} moved but no settings home names it")
                continue
            node = settings
            for part in home.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node != _coerce(c.value):
                problems.append(f"{path.name}: {c.key} should stand at settings.{home} with its value, "
                                "it does not")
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
    ap.add_argument("--tuning", default=None, metavar="DIR",
                    help=f"the tuning table's folder (default {TUNING_DIR.relative_to(ROOT)}/)")
    ap.add_argument("--arch", action="append", default=None, metavar="ARCH",
                    help="the cards' architecture (sm_61, gfx1201; repeat for mixed cards) instead of this machine's")
    ap.add_argument("configs", nargs="+", help="model config JSON files to migrate")
    a = ap.parse_args(argv)
    try:
        defaults = tuning_defaults(Path(a.tuning) if a.tuning else None)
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
        new, changes = migrate(cfg, defaults, config_archs(cfg) if a.arch is None else frozenset(a.arch),
                               machine_env=os.environ)
        print(render_report(path.name, changes))
        if not changed(changes):
            print(f"{path.name}: nothing to do (already migrated, or no env block)")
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