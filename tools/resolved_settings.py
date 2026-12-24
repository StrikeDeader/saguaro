#!/usr/bin/env python3
"""tools/resolved_settings.py - what SAGUARO_* settings a tree resolves for an arch and a config.

PLAN-p40-beta-divergence step 1: "SAGUARO_* defaults resolved for sm_61 + this config (write a tool that
prints the resolved settings for a config on a given arch for both trees and diff them)".

The tool resolves the same question two ways, per tree, and prints the result:

  1. the arch default rows, by compiling and running the tree's OWN lookup code
     (engines/qfn/src/core/nv_defaults.cpp + arch_defaults.cpp against a two-argument dump driver):
     nv_default_env for sm_* arches, arch_default_env + igpu_default_env for gfx* ones.  No re-implementation:
     a row that moved (P6 item 6, runtime/tuning/<family>.toml -> arch_rows_generated.hpp) or a changed
     match shows up as a difference here, not as a parsing bug.  The driver runs with every SAGUARO_* and
     SAGUARO_EMULATE_CC stripped from the environment, so the rows resolve as the engine's startup sees
     them before the user's settings are applied.

  2. the settings store (a tree with config/settings.toml): the schema's defaults, the config's
     "settings" block over them, and - where the tree carries one - the reader's old-form shim
     (settings_file.hpp's legacy_env_settings: the converted 1.3 names the environment still answers).
     A tree without settings.toml (1.3.13) resolves every name from the environment alone.

On top of those, a config's "env" block (which both servers hand to the engine's process environment)
and, in diff mode, the set of names each tree's sources read by literal getenv / saguaro_env: a name one
tree reads and the other does not (the 1.4 env ban's conversions: SAGUARO_HC_P40 and friends) is named,
because a config that sets it gets it honoured by one tree and ignored by the other.

Usage:
  python3 tools/resolved_settings.py --arch sm_61 [--config saguaro-qwen4-gate192k.json] [--json]
  python3 tools/resolved_settings.py --arch sm_61 --other <other-tree>   # resolve both, diff them

--other takes a tree directory (a 1.3.13 checkout, another branch's worktree).  The diff prints every
name whose resolution differs, in four kinds:

  DIFFERS        the resolved value differs
  SOURCE-MOVED   the value stands but the tree that reads it changed (env -> the settings store),
                 so a config's "env" block no longer reaches it - the name is dead in that tree
  READ-DROPPED   one tree's sources read the name by getenv, the other's do not
  ENV-ONLY       one tree resolves it from the environment (the other has no such read or no default)

and a summary counts the names that resolve identically.  Exit 0; with --strict, 1 when any DIFFERS.

CPU only: the driver compiles and runs without a GPU (the lookups are pure host code).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DRIVER_SRC = r"""
// resolved_settings.py's dump driver: the tree's own lookups, one arch, three tables.
#include "saguaro_qfn/core/nv_defaults.hpp"
#include "saguaro_qfn/core/arch_defaults.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dump <sm_MN|gfxname>\n"); return 2; }
    const std::string a = argv[1];
    if (a.compare(0, 3, "sm_") == 0) {
        const std::string rest = a.substr(3);
        int mj = 0, mn = 0;
        if (rest.size() == 2) { mj = rest[0] - '0'; mn = rest[1] - '0'; }
        else if (rest.size() == 3 && rest[0] == '1') { mj = 10 + (rest[1] - '0'); mn = rest[2] - '0'; }
        else { std::fprintf(stderr, "bad sm target\n"); return 2; }
        for (const auto& kv : strata::core::nv_default_env(mj, mn))
            std::printf("nv\t%s\t%s\n", kv.first.c_str(), kv.second.c_str());
        return 0;
    }
    for (const auto& kv : strata::core::arch_default_env(a.c_str()))
        std::printf("arch\t%s\t%s\n", kv.first.c_str(), kv.second.c_str());
    for (const auto& kv : strata::core::igpu_default_env(a.c_str(), true))
        std::printf("igpu\t%s\t%s\n", kv.first.c_str(), kv.second.c_str());
    return 0;
}
"""

_GETENV_RE = re.compile(r'getenv\(\s*"SAGUARO_([A-Za-z0-9_]+)"\s*\)')
_SAGUARO_ENV_RE = re.compile(r'saguaro_env\(\s*"(SAGUARO_[A-Za-z0-9_]+)"\s*\)')


def _scan_read_names(tree: Path) -> set[str]:
    """The names this tree's sources read by literal getenv / saguaro_env (third_party out, as the
    env-switch table's scan does).  SagUaro_env's argument carries the SAGUARO_ prefix; getenv's does not."""
    names: set[str] = set()
    for base in (tree / "src", tree / "engines"):
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in (".cu", ".cpp", ".cuh", ".hpp", ".h", ".cc"):
                continue
            if "third_party" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in _GETENV_RE.finditer(text):
                names.add("SAGUARO_" + m.group(1))
            for m in _SAGUARO_ENV_RE.finditer(text):
                names.add(m.group(1))
    return names


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("SAGUARO_"):
            del env[k]
    return env


def _dump_driver(tree: Path) -> Path:
    """Compile the tree's nv_defaults.cpp + arch_defaults.cpp against DRIVER_SRC; cache by content."""
    core = tree / "engines/qfn/src/core"
    nv_cpp, arch_cpp = core / "nv_defaults.cpp", core / "arch_defaults.cpp"
    if not nv_cpp.is_file() or not arch_cpp.is_file():
        raise SystemExit(f"{tree}: no engines/qfn/src/core/nv_defaults.cpp + arch_defaults.cpp to dump")
    sources = [nv_cpp.read_bytes(), arch_cpp.read_bytes()]
    gen = tree / "include/saguaro/config/arch_rows_generated.hpp"
    if gen.is_file():
        sources.append(gen.read_bytes())
    sources.append(DRIVER_SRC.encode())
    h = hashlib.sha256(b"".join(sources)).hexdigest()[:16]
    cache = ROOT / "scratch" / "resolved_settings"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"dump-{h}"
    if not binary.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".cpp", dir=cache, delete=False) as f:
            f.write(DRIVER_SRC)
            driver = Path(f.name)
        cmd = ["g++", "-std=c++17", "-O1", "-I", str(tree / "engines/qfn/include")]
        if (tree / "include").is_dir():
            cmd += ["-I", str(tree / "include")]
        cmd += [str(driver), str(nv_cpp), str(arch_cpp), "-o", str(binary) + ".tmp"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        driver.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise SystemExit(f"{tree}: the dump driver does not compile:\n{proc.stderr}")
        os.replace(str(binary) + ".tmp", binary)
    return binary


def _arch_rows(tree: Path, arch: str) -> dict[str, tuple[str, str]]:
    """{name: (value, source)} from the tree's own lookups, SAGUARO_* stripped from the environment."""
    binary = _dump_driver(tree)
    proc = subprocess.run([str(binary), arch], capture_output=True, text=True, env=_clean_env())
    if proc.returncode != 0:
        raise SystemExit(f"{tree}: the dump driver failed for {arch}: {proc.stderr}")
    out: dict[str, tuple[str, str]] = {}
    kind = {"nv": "nv row", "arch": "arch row", "igpu": "igpu row"}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] in kind:
            out[parts[1]] = (parts[2], kind[parts[0]])
    return out


def _load_settings_toml(tree: Path) -> dict | None:
    """The schema's defaults: {key: value} from config/settings.toml's [settings.*] sections, or None
    for a tree without the file (1.3.13)."""
    toml_path = tree / "config/settings.toml"
    if not toml_path.is_file():
        return None
    try:
        import tomllib
        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
    except Exception as e:  # a tree whose tomllib parse fails gets the regex fallback
        data = None
    out: dict[str, object] = {}
    if data is not None:
        section = data.get("settings") or {}
        for key, body in section.items():
            if isinstance(body, dict) and "default" in body:
                out[key] = body["default"]
        return out
    # the fallback: [settings.KEY] ... default = <literal>
    text = toml_path.read_text(encoding="utf-8")
    key = None
    for line in text.splitlines():
        m = re.match(r"\[settings\.([a-z0-9_]+)\]", line.strip())
        if m:
            key = m.group(1)
            continue
        if key and line.strip().startswith("default"):
            m2 = re.match(r'default\s*=\s*(.+?)\s*(?:#.*)?$', line.strip())
            if m2:
                lit = m2.group(1)
                if lit.startswith('"') and lit.endswith('"'):
                    out[key] = lit[1:-1]
                elif lit in ("true", "false"):
                    out[key] = lit == "true"
                else:
                    try:
                        out[key] = int(lit)
                    except ValueError:
                        try:
                            out[key] = float(lit)
                        except ValueError:
                            out[key] = lit
                key = None
    return out


def _shim_keys(tree: Path) -> list[str]:
    """The old-form shim's keys (settings_file.hpp's legacy_env_settings), empty when the tree has no
    shim.  The names are built at runtime ("SAGUARO_" + upper), so the parse looks for the quoted keys
    the shim's own reads name."""
    header = tree / "engines/qfn/include/saguaro_qfn/core/settings_file.hpp"
    if not header.is_file():
        return []
    text = header.read_text(encoding="utf-8", errors="replace")
    if "legacy_env_settings" not in text:
        return []
    keys: list[str] = []
    for m in re.finditer(r'upper_name\("([a-z0-9_]+)"\)', text):
        if m.group(1) not in keys:
            keys.append(m.group(1))
    return keys


def _fmt(value: object) -> str:
    if value is None:
        return "(unset)"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def resolve(tree: Path, arch: str, config: dict | None) -> dict[str, dict]:
    """{name: {"value": ..., "source": ..., "read": bool}} - the resolved settings for this tree.

    source: "nv row" / "arch row" / "igpu row" (the arch default tables), "settings.<key>" (the store),
    "shim env" (the old-form shim), "config env" / "process env" (the environment), or "site default"
    (no table and no environment names it: the read site's own default, which the tool cannot see).
    read: whether this tree's sources read the name by literal getenv / saguaro_env (the store's reads
    are not literal, so a store name reads False here by construction)."""
    rows = _arch_rows(tree, arch)
    defaults = _load_settings_toml(tree)
    shim = _shim_keys(tree) if defaults is not None else []
    reads = _scan_read_names(tree)
    cfg_env = (config or {}).get("env") or {}
    cfg_settings = (config or {}).get("settings") or {}
    proc_env = os.environ

    out: dict[str, dict] = {}

    def entry(name: str, value: object, source: str) -> None:
        out[name] = {"value": _fmt(value), "source": source, "read": name in reads}

    # the store's names (a tree with settings.toml): settings block > shim env > schema default
    if defaults is not None:
        for key, default in sorted(defaults.items()):
            name = "SAGUARO_" + key.upper()
            value, source = default, f"settings.{key}"
            if key in cfg_settings:
                value, source = cfg_settings[key], f"config settings.{key}"
            elif key in shim:
                shim_name = name
                if shim_name in cfg_env:
                    value, source = cfg_env[shim_name], "shim env (config env)"
                elif shim_name in proc_env:
                    value, source = proc_env[shim_name], "shim env"
            entry(name, value, source)
            if key not in shim and name in cfg_env:
                # the config's env block names a store-managed switch: this tree ignores it (the settings
                # block is the switch's home) - the one config shape a beta answers differently for
                out[name]["dead_env"] = cfg_env[name]

    # the arch rows (both trees): the row's value unless the environment already names it
    for name, (value, source) in sorted(rows.items()):
        if name in out:
            continue  # a store name: the store stands (the row's env write is what the store replaced)
        if name in cfg_env:
            entry(name, cfg_env[name], "config env")
        elif name in proc_env:
            entry(name, proc_env[name], "process env")
        else:
            entry(name, value, source)

    # every other name either tree reads: the environment, else the site's default
    for name in sorted(reads):
        if name in out:
            continue
        if name in cfg_env:
            entry(name, cfg_env[name], "config env")
        elif name in proc_env:
            entry(name, proc_env[name], "process env")
        else:
            entry(name, None, "site default")

    # no_peer: 1.3.13's top-level config key; 1.4's settings.no_peer (the server carries the old key over)
    no_peer = None
    if config:
        if isinstance(cfg_settings.get("no_peer"), bool):
            no_peer = cfg_settings["no_peer"]
        elif isinstance(config.get("no_peer"), bool):
            no_peer = config["no_peer"]
    entry("NO_PEER (config key)", no_peer, "config no_peer")
    return out


def _load_config(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"no config at {path}")
    with open(p, "rb") as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--arch", required=True, help="sm_60 / sm_61 / sm_75 / sm_86 / gfx1200 / gfx1201 / gfx1151 / ...")
    ap.add_argument("--config", help="the model config JSON (reads its env / settings blocks and no_peer)")
    ap.add_argument("--other", help="a second tree to resolve and diff against (the 1.3.13 checkout)")
    ap.add_argument("--json", action="store_true", help="print the resolved table as JSON")
    ap.add_argument("--strict", action="store_true", help="exit 1 when the diff has any DIFFERS")
    args = ap.parse_args(argv)

    config = _load_config(args.config)
    here = resolve(ROOT, args.arch, config)

    if not args.other:
        if args.json:
            print(json.dumps(here, indent=1, sort_keys=True))
        else:
            print(f"# {ROOT} - {args.arch}" + (f" - config {args.config}" if args.config else ""))
            for name in sorted(here):
                e = here[name]
                note = ""
                if "dead_env" in e:
                    note = f"   [the config's env sets {name}={e['dead_env']}; this tree ignores it - the settings block is the home]"
                print(f"{name:44s} {e['value']:>12s}  {e['source']}" + ("" if e["read"] else "   (no literal read)") + note)
        return 0

    other_tree = Path(args.other)
    if not other_tree.is_dir():
        raise SystemExit(f"--other: {other_tree} is not a directory")
    there = resolve(other_tree, args.arch, config)

    names = sorted(set(here) | set(there))
    kinds: dict[str, list[str]] = {"DIFFERS": [], "SOURCE-MOVED": [], "READ-DROPPED": [], "ENV-ONLY": []}
    same = 0
    for name in names:
        a, b = there.get(name), here.get(name)
        if a is None or b is None:
            # one tree's sources read the name, the other's do not (the env ban's conversions:
            # SAGUARO_SPEC_PROB and friends): a read that left the tree, not a value that changed
            kinds["READ-DROPPED" if (a or b)["read"] else "ENV-ONLY"].append(name)
            continue
        if a["value"] == b["value"] and a["source"] == b["source"]:
            same += 1
            continue
        if a["value"] != b["value"]:
            kinds["DIFFERS"].append(name)
        elif a["read"] != b["read"]:
            kinds["READ-DROPPED"].append(name)
        elif "settings." in a["source"] or "settings." in b["source"] or "shim" in b["source"]:
            kinds["SOURCE-MOVED"].append(name)
        else:
            kinds["ENV-ONLY"].append(name)

    if args.json:
        print(json.dumps({"same": same, **kinds}, indent=1))
    else:
        print(f"# {other_tree}  ->  {ROOT}   (arch {args.arch}"
              + (f", config {args.config}" if args.config else "") + ")")
        width = max((len(n) for n in names), default=20)
        for kind, rows in kinds.items():
            if not rows:
                continue
            print(f"\n== {kind} ({len(rows)}) ==")
            for name in rows:
                a, b = there.get(name), here.get(name)
                av = f"{a['value']} ({a['source']})" if a else "-"
                bv = f"{b['value']} ({b['source']})" if b else "-"
                mark = "   [the config's env name is dead on this side]" if b and "dead_env" in b else ""
                print(f"  {name:<{width}s} 1.3-side: {av:<36s} here: {bv}{mark}")
        print(f"\n{same} names resolve identically; "
              + ", ".join(f"{k}: {len(v)}" for k, v in kinds.items() if v))
    return 1 if args.strict and kinds["DIFFERS"] else 0


if __name__ == "__main__":
    sys.exit(main())