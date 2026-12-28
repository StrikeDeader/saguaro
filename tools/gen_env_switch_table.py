#!/usr/bin/env python3
"""tools/gen_env_switch_table.py - generate serve/env_switches.py: every SAGUARO_* switch the engines read, by name.

    python3 tools/gen_env_switch_table.py           (writes serve/env_switches.py)
    python3 tools/gen_env_switch_table.py --check   (exit 1 while that file is not what the scan gives)

Since 1.3.2 the engines read settings by their SAGUARO_* names only, in two read shapes: saguaro_env("X")
(include/saguaro/platform/saguaro_env.hpp: it reads SAGUARO_X, no bare fallback) and std::getenv("SAGUARO_X").  The
scan takes both shapes from the engine sources - src/ and engines/, the vendored third_party/ trees out - and
writes the one set of names serve/server.py's start warning (a config's env under an old name the engine
ignores: PLAN-cfg-legacy-env-warn) and tools/migrate_env_names.py (renaming those keys) work from.
serve/test_legacy_env_warn.py fails while the file is not current; regenerate after touching an engine's reads.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "serve" / "env_switches.py"
TREES = ("src", "engines", "models/qfn", "runtime/mem")   # (models/qfn, runtime/mem: what left generate.cpp)
EXT = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".mm"}
# saguaro_env("X") reads SAGUARO_X; getenv("SAGUARO_X") reads that name (std::getenv matches too)
READS = (re.compile(r'\bsaguaro_env\s*\(\s*"([A-Za-z0-9_]+)"'),
         re.compile(r'\bgetenv\s*\(\s*"SAGUARO_([A-Za-z0-9_]+)"'))

HEADER = '''"""serve/env_switches.py - every SAGUARO_* setting the engines read, by name.

GENERATED - do not edit by hand:  python3 tools/gen_env_switch_table.py   (writes this file; --check verifies it).
The scan (tools/gen_env_switch_table.py) takes both read shapes - saguaro_env("X") in src/ and engines/ and
getenv("SAGUARO_<X>") there, the vendored third_party/ trees out - and serve/test_legacy_env_warn.py fails while
this file is not what the scan gives.  serve/server.py's start warning (a config's env under an old name the
engine ignores) and tools/migrate_env_names.py (renaming those keys) work from this set.
"""
from __future__ import annotations

SWITCHES = frozenset({
'''


def scan(root: Path = ROOT) -> set:
    """The set of SAGUARO_* names the engine sources read, by either shape."""
    names = set()
    for tree in TREES:
        for p in sorted((root / tree).rglob("*")):
            if p.suffix not in EXT or not p.is_file() or "third_party" in p.parts:
                continue
            for line in p.read_text(errors="replace").splitlines():
                if line.lstrip().startswith("//"):
                    continue
                for rx in READS:
                    names.update("SAGUARO_" + m.group(1) for m in rx.finditer(line))
    return names


def render(names: set) -> str:
    return HEADER + "".join(f'    "{n}",\n' for n in sorted(names)) + "})\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="exit 1 while serve/env_switches.py is not what the scan gives")
    a = ap.parse_args(argv)
    names = scan()
    text = render(names)
    if a.check:
        now = OUT.read_text(encoding="utf-8") if OUT.is_file() else None
        if now != text:
            print(f"{OUT.relative_to(ROOT)} is not what the scan gives - run: python3 tools/gen_env_switch_table.py",
                  file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(names)} switches written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())