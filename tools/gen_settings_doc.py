#!/usr/bin/env python3
"""tools/gen_settings_doc.py - the user-settings table in docs/SETTINGS.md, generated from
config/settings.toml (1.4 P6 item 1; SPEC CFG-1; PLAN-p6-settings-complete).

    python3 tools/gen_settings_doc.py           (writes the section)
    python3 tools/gen_settings_doc.py --check   (exit 1 while the section is not what this file gives)

The schema is the source: every key with its type, default, range, the rule it serves, the old flag /
config key it replaces (`replaces`) and its one-line doc - the table is the schema rendered, nothing is
added or fixed up here.  The section sits between its two markers at the end of docs/SETTINGS.md (the
hand-written SAGUARO_* env table above it stays hand-written; the env NAMES are
PLAN-p6-names-classify's).  tools/test_gen_settings_doc.py pins the section against the file.

CPU only, no engine, no GPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import settings_schema as SS  # noqa: E402

DOC = ROOT / "docs" / "SETTINGS.md"
START = ("<!-- GENERATED-SETTINGS-TABLE-START - do not edit between these markers by hand: "
         "python3 tools/gen_settings_doc.py writes this section from config/settings.toml -->")
END = "<!-- GENERATED-SETTINGS-TABLE-END -->"


def _walk(spec, prefix=""):
    """Every entry of the schema as (dotted path, entry), a table's fields under it, file order."""
    for key, entry in spec.items():
        yield f"{prefix}{key}", entry
        yield from _walk(entry["fields"], f"{prefix}{key}.")


def _cell(text) -> str:
    """One table cell: pipes escaped (the schema's docs are one line each, never a pipe)."""
    return str(text).replace("|", "\\|")


def _default_of(entry) -> str:
    t = entry["type"]
    if isinstance(t, list):
        t = t[0]
    if t == "table":
        return "(free-form)" if entry.get("free") else "(from its fields)"
    if "default" not in entry:
        return "(none - stays absent)"
    d = entry["default"]
    if isinstance(d, str):
        return f"`{d}`"
    if isinstance(d, bool):
        return "`true`" if d else "`false`"
    if isinstance(d, list):
        return "`[]`" if not d else "`[" + ", ".join(str(x) for x in d) + "]`"
    return f"`{d}`"


def _range_of(entry) -> str:
    t = entry["type"]
    if isinstance(t, list):
        parts = []
        for member in t:
            parts.append(_member_range(member, entry))
        return ", ".join(p for p in parts if p)
    if t == "array":
        base = f"item {entry['item_type']}"
        lo, hi = entry.get("min"), entry.get("max")
        if lo is not None and hi is not None:
            return f"{base}, {lo}..{hi}"
        if lo is not None:
            return f"{base}, at least {lo}"
        if hi is not None:
            return f"{base}, at most {hi}"
        return base
    if t in ("int", "float"):
        return _member_range(t, entry)
    if t == "string" and entry.get("choices") is not None:
        return "one of: " + ", ".join(f"`{c}`" for c in entry["choices"])
    return ""


def _member_range(member, entry) -> str:
    lo, hi = entry.get("min"), entry.get("max")
    if member in ("int", "float"):
        if lo is not None and hi is not None:
            return f"{member} {lo}..{hi}"
        if lo is not None:
            return f"{member} at least {lo}"
        if hi is not None:
            return f"{member} at most {hi}"
    return ""


def _type_of(entry) -> str:
    t = entry["type"]
    if isinstance(t, list):
        return " or ".join(t)
    if t == "array":
        return f"array of {entry['item_type']}"
    if t == "table":
        return "table (free-form)" if entry.get("free") else "table"
    return t


def _replaces_of(entry) -> str:
    return ", ".join(f"`{old}`" for old in entry.get("replaces") or [])


def _row(path, entry) -> str:
    return ("| `" + _cell(path) + "` | " + _cell(_type_of(entry)) + " | " + _cell(_default_of(entry))
            + " | " + _cell(_range_of(entry)) + " | " + _cell(_replaces_of(entry)) + " | "
            + _cell(entry["rule"]) + " | " + _cell(entry["doc"].strip()) + " |")


INTRO = ("Every user setting the server and the setup know, generated from `config/settings.toml`. "
         "**A setting with a flag or key in the Replaces column: set it with that flag, or with that key at "
         "the top level of the model config.** In 1.4.0 it has no effect inside the config's `\"settings\"` "
         "block: a start says so in one line, and does not start when it is `api_key`, `host`, `allow` or "
         "`cors_origins`. A setting with an empty Replaces column goes into the `\"settings\"` block "
         "([SETTINGS-TOML.md](SETTINGS-TOML.md)); `no_peer` goes there too. The Qwen engine stops the load "
         "on an unknown or invalid key in the block; `python3 tools/settings_schema.py <config.json>` checks "
         "it before a start. The `SAGUARO_*` engine switches above this table are a different layer; no "
         "setting here comes from the environment.")


def render() -> str:
    """The whole generated section, markers included, ending with a newline."""
    schema = SS.load_schema()
    lines = [START, "",
             "## User settings (`config/settings.toml`)", "",
             INTRO, "",
             "| Setting | Type | Default | Range | Replaces | Rule | What it does |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for path, entry in _walk(schema):
        lines.append(_row(path, entry))
    lines += ["", END, ""]
    return "\n".join(lines)


def splice(text: str, section: str) -> str:
    """The document with the section in it: replaced between the markers when they are there, appended
    at the end (separated by a blank line) when they are not.  Idempotent."""
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        return head + section.rstrip("\n") + tail
    body = text.rstrip("\n")
    return body + "\n\n" + section.rstrip("\n") + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while docs/SETTINGS.md's section is not what the schema gives")
    ap.add_argument("--doc", default=None, help=argparse.SUPPRESS)   # (the tests: another document)
    a = ap.parse_args(argv)
    doc = Path(a.doc) if a.doc else DOC
    section = render()
    if a.check:
        now = doc.read_text(encoding="utf-8") if doc.is_file() else None
        if now is None or START not in now or END not in now or splice(now, section) != now:
            print(f"{doc.relative_to(ROOT)}'s settings table is not what the schema gives - run: "
                  "python3 tools/gen_settings_doc.py", file=sys.stderr)
            return 1
        return 0
    text = doc.read_text(encoding="utf-8") if doc.is_file() else ""
    doc.write_text(splice(text, section), encoding="utf-8")
    schema = SS.load_schema()
    print(f"{doc.relative_to(ROOT)}: the user-settings table ({sum(1 for _ in _walk(schema))} keys, "
          f"{len(schema)} of them top level) written from config/settings.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())