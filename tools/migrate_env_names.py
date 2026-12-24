#!/usr/bin/env python3
"""tools/migrate_env_names.py - rename a JSON config's old setting names to the ones the engines read (JSON in/out,
values unchanged), for the configs the 1.3.2 rename left behind (mangonel's DeepSeek hand configs: 25 / 10 keys
DS4_*, every such switch silently OFF since - DeepSeek's load went 43 s -> 18.6 min with DS4_COPY_DIRECT ignored).

    python3 tools/migrate_env_names.py [--write] <config.json>...

Default prints what would change; --write rewrites each file, keeping the old copy as <file>.bak-<date>-pre-env-names.
What it changes: the top-level "env"'s keys that are NOT SAGUARO_-prefixed and whose SAGUARO_<key> form is a switch
the engines read (serve/env_switches.py, generated from the source) become SAGUARO_<key>, their value word for word;
a SAGUARO_ twin already in the env keeps its value (the engines read it first) and the bare key goes away.  Keys of
neither kind (CUDA_*, HIP_*, OMP_*, ...) and the old MAYA_* / STRATA_* names (tools/saguaro/migrate_configs.py's)
stay word for word; everything outside "env" stays word for word.  After a write, old vs new is verified by parsing
both files: every renamed key's value stands under its new name, every untouched key is identical, the rest of the
config is untouched.  Idempotent; a config the start already rewrote has nothing to do.  The server's one loud
start line per such config names this tool (serve/server.py: legacy_env_names_note).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serve.env_switches import SWITCHES  # noqa: E402  (generated: the engines' SAGUARO_* reads)


def rename_key(key) -> str:
    """The engine's name for an env key: SAGUARO_<key> where the engines read that switch, the key itself otherwise
    (already SAGUARO_*, or a name of neither kind - CUDA_*, HIP_*, OMP_*, the old MAYA_* / STRATA_*)."""
    k = str(key)
    return "SAGUARO_" + k if not k.startswith("SAGUARO_") and "SAGUARO_" + k in SWITCHES else k


def migrate(cfg: dict) -> tuple:
    """(the config with its env's old names renamed, the changes as (old key, new key) pairs - a None new key means
    the bare key goes away because its SAGUARO_ twin keeps its value).  Values unchanged; everything outside "env"
    word for word; the env's key order kept."""
    e = cfg.get("env")
    if not isinstance(e, dict):
        return cfg, []
    out, changes = {}, []
    for k, v in e.items():
        nk = rename_key(k)
        if nk == str(k):
            out[k] = v
        elif nk in e:                                   # (the SAGUARO_ twin is already there: the engines read it -
            changes.append((str(k), None))              #  its value stands, the bare key goes away)
        else:
            out[nk] = v
            changes.append((str(k), nk))
    new = dict(cfg)
    new["env"] = out
    return new, changes


def verify(old: dict, new: dict) -> None:
    """Old vs new by parsing: every renamed key's value stands under its new name (a twin's keeps its own), every
    untouched key is identical, and everything outside "env" is word for word.  AssertionError when not."""
    oe, ne = old.get("env"), new.get("env")
    assert isinstance(oe, dict) and isinstance(ne, dict), "the env did not survive the rewrite"
    renamed = {str(k): rename_key(k) for k in oe if rename_key(k) != str(k)}
    produced = set(renamed.values())
    for k, v in ne.items():
        if k in oe and k not in produced:
            assert oe[k] == v, f"{k}'s value changed: {oe[k]!r} -> {v!r}"
        elif k in produced:
            src = [ok for ok, nk in renamed.items() if nk == k]
            assert len(src) == 1, f"{k} came from nowhere"
            want = oe[k] if k in oe else oe[src[0]]      # (a twin's own value stands when there was one)
            assert ne[k] == want, f"{k}'s value is not the old one's: {want!r} -> {ne[k]!r}"
        else:
            raise AssertionError(f"{k} is in the new env and nowhere in the old")
    for k, nk in renamed.items():
        if nk is not None:
            assert k not in ne, f"the old name {k} survived the rewrite"
    assert {k: v for k, v in old.items() if k != "env"} == {k: v for k, v in new.items() if k != "env"}, \
        "something outside the env changed"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help="write the migrated config (old copy: <file>.bak-<date>-pre-env-names)")
    ap.add_argument("configs", nargs="+", type=Path)
    a = ap.parse_args(argv)
    stamp = dt.date.today().isoformat()
    rc = 0
    for p in a.configs:
        try:
            raw = p.read_text(encoding="utf-8-sig")
        except OSError as e:
            print(f"{p}: {e}", file=sys.stderr)
            rc = 1
            continue
        try:
            old = json.loads(raw)
        except ValueError as e:
            print(f"{p}: not JSON ({e}) - left alone", file=sys.stderr)
            rc = 1
            continue
        new, changes = migrate(old)
        if not changes:
            print(f"{p}: nothing to do (its env's names are the engines' own)")
            continue
        for k, nk in changes:
            print(f"{p}: {k} -> {nk}" if nk else f"{p}: {k} dropped (its SAGUARO_ twin keeps its value)")
        if not a.write:
            print(f"{p}: {len(changes)} settings to rename - run with --write to do it (a .bak is kept)")
            continue
        bak = p.with_name(p.name + f".bak-{stamp}-pre-env-names")
        bak.write_text(raw, encoding="utf-8")
        p.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
        verify(json.loads(bak.read_text(encoding="utf-8")), json.loads(p.read_text(encoding="utf-8")))
        print(f"{p}: {len(changes)} settings renamed, verified (old copy: {bak.name})")
    return rc


if __name__ == "__main__":
    sys.exit(main())