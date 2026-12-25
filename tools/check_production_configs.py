#!/usr/bin/env python3
"""tools/check_production_configs.py - the P6 item 10 gate check (ref/PLAN-migration.md P6 item 10: "Live
configs migrated by the stock update; no overrides in production configs (gate check)"; ARCH 4's layer 4:
"Overrides: registered, expiring, printed; none in production configs").

FAILS when a production config still carries an override the tuning table already gives - an env switch
whose value EQUALS the tuning row's default (tuning/*.toml's [[row]] values, via
tools/migrate_live_config.py's own classification): the stock --update's migration drops those (the
engines inject the same values themselves, setenv(..., 0)), so one still in a production config means the
migration did not run there, or the key went back in by hand.  release_gate.py runs this over the
production install's configs (the prod-configs step, read-only); the fix is the stock ./saguaro.sh
--update on production, or the keys out by hand.

An override that DIFFERS from the row's default is a NOTE, never a FAIL: the migration keeps those (dropping
one would change an answer - the plan's migration drops "when they equal the tuning row's default", nothing
wider), and the operator's call it is - the same standing as the tuning table's own rows being the tested
defaults production should run.  Unknown switches (no home yet) are neither: the migration reports them,
this check has nothing to say about them.

    python3 tools/check_production_configs.py <config.json> ...     # named configs
    python3 tools/check_production_configs.py --install DIR         # an install's configs (config_names' list:
                                                                     #   saguaro-*/maya-*.json, sidecars out)
    python3 tools/check_production_configs.py --tuning DIR          # another tuning table's folder
    python3 tools/check_production_configs.py --install DIR --after-update [--work DIR]
                                                                     # what the configs WILL be: copies migrated

--after-update (the release gate's prod-configs step on a prerelease, where production still runs the older
release): the configs are COPIED to a work folder on disk (tools/qwen4/gate_work.py's default_work under this
tree's var/gate-work/, or --work), the candidate's own live-config migration (migrate_live_config.migrate -
what the stock --update runs per config, saguaro.py's do_update) runs over the copies, and the check runs on
the migrated copies: a key the migration removes is a NOTE, one that survives it FAILS.  The production files
are only read.  The check's own work folder is removed when the check ends - the plan tools-tmp-cleanup;
--keep-work keeps it for debugging and prints its path then (a --work folder is the caller's and always stays).

Exit 0 when every config is clean (a missing install folder or one without configs is clean too - nothing
to check, the build-log step's own rule, said), 1 on any FAIL, 2 on a config or table that cannot be read.
CPU only, no engine, no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import migrate_live_config as MC  # noqa: E402  the migration's own classification: one source


def check_config(cfg: dict, defaults: dict, archs=None, machine_env=None) -> tuple:
    """One config's verdict: (fails, notes) as lists of (key, value, reason) - the fails being the env
    switches the tuning table already gives (equal to the row's default: the migration drops them), the
    notes the overrides of a row default (different: kept by the migration, the operator's call).
    `machine_env`: the process environment the engine would read a row's off switch from (os.environ
    where the check runs); None = the config's env alone."""
    env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    fails, notes = [], []
    for key, value in env.items():
        text = "" if value is None else str(value)
        candidates = (str(key),) if str(key).startswith("SAGUARO_") else (str(key), "SAGUARO_" + str(key))
        default = None
        for candidate in candidates:
            if candidate in defaults:
                default = defaults[candidate]
                break
        if default is None:
            continue
        fate, why = MC.tuning_fate(text, default, archs, env, machine_env)
        if fate == "given":
            fails.append((str(key), text, why))
        elif fate == "override":
            notes.append((str(key), text, why))
    return fails, notes


def check_after_update(paths: list, defaults: dict, work: Path, migrate=None, archs=None, machine_env=None) -> tuple:
    """The configs as the stock --update leaves them: each copied into `work` (the original only read), the
    candidate's migration run over the copy, the migrated copy written beside it and checked.  Returns (rc,
    n_fails, n_notes) after printing a NOTE per key the migration removes and the check's lines on the copy."""
    migrate = MC.migrate if migrate is None else migrate
    work.mkdir(parents=True, exist_ok=True)
    rc, n_fails, n_notes = 0, 0, 0
    for i, path in enumerate(paths):
        copy_path = work / f"{i:02d}-{path.name}"
        try:
            text = path.read_text(encoding="utf-8-sig")
            copy_path.write_text(text, encoding="utf-8")
            cfg = json.loads(text)
        except (OSError, ValueError) as e:
            print(f"{path}: cannot read: {e}", file=sys.stderr)
            rc = 2
            continue
        try:
            cards = MC.config_archs(cfg) if archs is None else archs
            migrated, changes = migrate(cfg, defaults, cards, machine_env)
        except ValueError as e:
            print(f"FAIL {path.name}: the migration cannot run on it: {e}")
            n_fails += 1
            continue
        copy_path.with_name(copy_path.stem + ".migrated.json").write_text(json.dumps(migrated, indent=1),
                                                                         encoding="utf-8")
        for c in changes:
            if c.action in ("drop", "move"):
                n_notes += 1
                print(f"NOTE {path.name}: {c.key}={c.value} - the stock --update's migration removes it "
                      f"({c.reason})")
        fails, notes = check_config(migrated, defaults, cards, machine_env)
        n_fails += len(fails)
        n_notes += len(notes)
        for key, value, reason in fails:
            print(f"FAIL {path.name}: {key}={value} - {reason}; it survives the stock --update's migration "
                  f"(take the key out)")
        for key, value, reason in notes:
            print(f"NOTE {path.name}: {key}={value} - {reason}; kept by the migration: the operator's call")
        if not fails:
            print(f"OK {path.name}: after the update's migration no override the tuning table already gives")
    return (1 if n_fails else rc), n_fails, n_notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--install", default=None, metavar="DIR",
                    help="an install's folder: check its configs (config_names' list - saguaro-*/maya-*.json, "
                         "the sidecars and old copies out); a missing folder or none in it is clean")
    ap.add_argument("--tuning", default=None, metavar="DIR",
                    help=f"the tuning table's folder (default {MC.TUNING_DIR.relative_to(ROOT)}/)")
    ap.add_argument("--after-update", action="store_true",
                    help="check the configs as the stock --update's migration will leave them (copies in a "
                         "work folder; the originals only read)")
    ap.add_argument("--work", default=None, metavar="DIR",
                    help="--after-update's work folder (default: var/gate-work/prod-configs-* in this tree)")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep --after-update's work folder when it is the check's own (default: removed when "
                         "the check ends; a kept folder's path prints)")
    ap.add_argument("--arch", action="append", default=None, metavar="ARCH",
                    help="the cards' architecture (sm_61, gfx1201; repeat for mixed cards) instead of this machine's")
    ap.add_argument("configs", nargs="*", help="model config JSON files to check")
    a = ap.parse_args(argv)
    paths = [Path(c) for c in a.configs]
    archs = None if a.arch is None else frozenset(a.arch)
    if a.install is not None:
        install = Path(a.install)
        if not install.is_dir():
            print(f"no production install at {install} - nothing to check")
            return 0
        import config_names as CN
        found = [p for p in CN.list_configs(install) if p not in paths]
        if not found and not paths:
            print(f"no configs in {install} - nothing to check")
            return 0
        paths.extend(found)
    if not paths:
        ap.error("name the configs, or --install the folder they live in")
    try:
        defaults = MC.tuning_defaults(Path(a.tuning) if a.tuning else None)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    if a.after_update:
        sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
        import gate_work
        gate_work.set_keep(a.keep_work)
        if a.work:
            work = Path(a.work)
        else:
            work = gate_work.default_work(ROOT, "prod-configs-")
        print(f"# the configs copied to {work}, migrated there as the stock --update would")
        try:
            rc, n_fails, n_notes = check_after_update(paths, defaults, work, archs=archs, machine_env=os.environ)
            print(f"# {len(paths)} config(s) checked after the update's migration: {n_fails} FAIL, {n_notes} NOTE")
        finally:
            # (the check's own folder goes when the check ends - the saved conversations of a gate run's leftovers
            # are what filled $TMPDIR; --keep-work keeps it and prints its path)
            gate_work.remove_owned()
        return rc
    rc, n_fails, n_notes = 0, 0, 0
    for path in paths:
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as e:
            print(f"{path}: cannot read: {e}", file=sys.stderr)
            rc = 2
            continue
        fails, notes = check_config(cfg, defaults, MC.config_archs(cfg) if archs is None else archs,
                                    machine_env=os.environ)
        n_fails += len(fails)
        n_notes += len(notes)
        for key, value, reason in fails:
            print(f"FAIL {path.name}: {key}={value} - {reason}; the stock --update's migration drops it "
                  f"(run it on the install, or take the key out)")
        for key, value, reason in notes:
            print(f"NOTE {path.name}: {key}={value} - {reason}; kept by the migration: the operator's call")
        if not fails and not notes:
            print(f"OK {path.name}: no override the tuning table already gives")
    print(f"# {len(paths)} config(s) checked: {n_fails} FAIL, {n_notes} NOTE")
    return 1 if n_fails else rc


if __name__ == "__main__":
    raise SystemExit(main())