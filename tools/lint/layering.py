#!/usr/bin/env python3
"""tools/lint/layering.py - the ARCH layering lint, warn-only.

The layer map of ref/ARCH-saguaro.md (round 4) as a small table in this script:

- ARCH section 0: "Dependency direction is strictly downward; config, obs,
  artifact are leaves" and "No runtime module includes models/". The target
  engine stack (app/serve/sched/... over gpu/ over platform/, leaves
  config/obs/artifact) is not split in this tree yet, so the table maps the
  tree's own directories onto the ARCH layers: families (the models/<family>
  code), runtime (the shared runtime and the engine's own runtime trees),
  kernels, platform, artifact (a leaf). tests sits on top: a test may include
  anything (ARCH section 15). A C++ file may #include a file of its own layer
  or of a layer below it; an edge that points up is a violated edge.
- ARCH section 16 keeps the server self-contained (serve/http, serve/auth,
  serve/queue, serve/families, ..., serve/driver) and section 3 deletes the
  fit models from under serve/: the Python table lets tools/ and root import
  serve/, but serve/ imports nothing outside itself - the engine is a separate
  process driven over a pipe (ARCH section 1: "An in-process API was
  rejected"), so serve/'s imports of tools/ (the fit models, config_names),
  of root (setup, saguaro) and of the engine's own strata_control package are
  the coupling sections 1, 3, 4.2 and 16 move out (the driver into
  serve/driver/).

Warnings only: the exit code is 0 always, with or without violations. The
counts per violated edge (from layer -> to layer: number of include or import
sites) go to stdout; --detail lists every site; --rules prints the table this
script checks against.

Usage:
    python3 tools/lint/layering.py [--detail] [--rules] [ROOT]

CPU only: text scanning. No GPU, no engine, no build, no network.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --- the layer map ----------------------------------------------------------
#
# C++ layers, top to bottom; a file may include its own layer or one below.
# ARCH-saguaro.md section 0 is the source; the mapping of the tree's
# directories is this table (see the module docstring for the rationale).
CPP_LAYER_ORDER = ("tests", "app", "families", "runtime", "kernels", "platform", "artifact")

# Path prefixes, first match wins (most specific first).
CPP_DIR_RULES = (
    ("tests/", "tests"),
    ("app/model_host/tests/", "tests"),
    ("app/", "app"),           # (the composition root: the program that names the runtime and the families)
    ("models/", "families"),
    ("bench/", "tests"),
    ("engines/qfn/tests/", "tests"),
    ("engines/qfn/bench/", "tests"),
    ("engines/qfn/metal/tests/", "tests"),
    ("engines/qfn/metal/probe/", "tests"),
    ("engines/qfn/metal/tools/", "tests"),
    ("engines/qfn/tools/", "tests"),
    ("tools/", "tests"),
    ("cmake/", "tests"),
    ("src/ds4/", "families"),
    ("src/hy4/", "families"),
    ("src/ik2/", "families"),
    ("src/ling/", "families"),
    ("src/mm3/", "families"),
    ("src/metal/", "families"),
    ("include/saguaro/kernels/", "kernels"),
    ("src/kernels/", "kernels"),
    ("engines/qfn/include/saguaro_qfn/kernels/", "kernels"),
    ("engines/qfn/src/kernels/", "kernels"),
    ("include/saguaro/platform/", "platform"),
    ("src/platform/", "platform"),
    ("engines/qfn/include/saguaro_qfn/platform/", "platform"),
    ("engines/qfn/src/platform/", "platform"),
    ("include/saguaro/artifact/", "artifact"),
    ("src/artifact/", "artifact"),
    ("engines/qfn/include/saguaro_qfn/artifact/", "artifact"),
    ("engines/qfn/src/artifact/", "artifact"),
    ("include/saguaro/", "runtime"),
    ("src/", "runtime"),
    ("runtime/", "runtime"),
    ("engines/qfn/", "runtime"),
)

# A file whose name matches one of these is a test wherever it lives. The
# suffix rule applies to implementation files only, so a shipped header that
# happens to end in a test word (src/ling/ling_parity.hpp is the CPU parity
# lane, not a test) stays in its directory's layer; headers are classified by
# directory alone.
CPP_TEST_STEMS = ("_test", "_parity", "_bench", "_stress")
CPP_IMPL_EXTS = (".cpp", ".cc", ".cu", ".c", ".mm", ".m")
CPP_SOURCE_EXTS = (".cpp", ".cc", ".cu", ".cuh", ".hpp", ".h", ".c", ".mm", ".m")

# Python layers and, per layer, the module layers its imports may name.
PY_ALLOWED = {
    "server": ("server",),
    "tools": ("tools", "server", "root", "engine"),
    "root": ("root", "tools", "server", "engine"),
    "engine": ("engine",),
    "tests": ("server", "tools", "root", "engine"),
}

PY_DIR_RULES = (
    ("serve/", "server"),
    ("tools/", "tools"),
    ("engines/qfn/strata_control/", "engine"),
    ("engines/qfn/tools/", "tests"),
    ("engines/qfn/metal/tools/", "tests"),
    ("bench/", "tests"),
    ("tests/", "tests"),
    ("cmake/", "tests"),
)

# Directories never scanned (reference copies, vendored code, data, build).
SKIP_DIRS = frozenset({
    ".git", ".venv", "__pycache__", "bench_results", "build", "configs", "data",
    "docs", "node_modules", "ref", "scratch", "sessions", "third_party", "var",
})

# Include roots for a quoted #include that is not relative to its file, in order.
CPP_INCLUDE_ROOTS = ("include/", "engines/qfn/include/", "src/", "engines/qfn/src/", "")

# Basename-fallback search dirs, for a bare include (e.g. "sf_codecs.h") the
# roots do not resolve; the includer's own tree is preferred among matches.
FALLBACK_DIRS = ("src/", "include/", "engines/qfn/src/", "engines/qfn/include/")

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
PY_IMPORT_RE = re.compile(r"^\s*import\s+(.+)$")
PY_FROM_RE = re.compile(r"^\s*from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\b")


# --- results ----------------------------------------------------------------

@dataclass
class Violation:
    kind: str        # "include" | "import"
    from_layer: str
    to_layer: str
    src: str         # repo-relative file carrying the edge
    line: int
    target: str      # resolved target path (include) or module name (import)


@dataclass
class ScanResult:
    violations: list = field(default_factory=list)
    cpp_files: int = 0
    py_files: int = 0
    includes_seen: int = 0
    includes_unresolved: int = 0
    includes_ambiguous: int = 0
    imports_seen: int = 0
    imports_in_tree: int = 0

    def counts(self):
        out = {}
        for v in self.violations:
            key = (v.from_layer, v.to_layer)
            out[key] = out.get(key, 0) + 1
        return out


# --- classification ---------------------------------------------------------

def cpp_layer(rel: str):
    name = rel.rsplit("/", 1)[-1]
    stem, ext = os.path.splitext(name)
    if ext in CPP_IMPL_EXTS and (stem.startswith("test_") or stem.endswith(CPP_TEST_STEMS)):
        return "tests"
    for prefix, layer in CPP_DIR_RULES:
        if rel.startswith(prefix):
            return layer
    return None


def py_layer(rel: str):
    name = rel.rsplit("/", 1)[-1]
    if name.startswith("test_"):
        return "tests"
    for prefix, layer in PY_DIR_RULES:
        if rel.startswith(prefix):
            return layer
    if "/" not in rel:
        return "root"
    return None


def build_module_registry(root: Path):
    """The importable module names this tree defines, and their layer."""
    reg = {}
    for p in sorted(root.glob("*.py")):
        reg.setdefault(p.stem, "root")
    tools_dir = root / "tools"
    if tools_dir.is_dir():
        # The folder's own head name is a module too: `import tools.x` and
        # `from tools import x` (serve/test_*.py do both) used to resolve to
        # nothing because only the names *under* tools/ were registered.
        reg.setdefault("tools", "tools")
        for p in sorted(tools_dir.glob("*.py")):
            reg.setdefault(p.stem, "tools")
        for d in sorted(tools_dir.iterdir()):
            if d.is_dir() and (d / "__init__.py").exists():
                reg.setdefault(d.name, "tools")
    if (root / "serve").is_dir():
        reg.setdefault("serve", "server")
    if (root / "engines" / "qfn" / "strata_control").is_dir():
        reg.setdefault("strata_control", "engine")
    return reg


def includer_tree(rel: str) -> str:
    if rel.startswith("src/"):
        return "src/"
    if rel.startswith("include/"):
        return "include/"
    if rel.startswith("engines/qfn/"):
        return "engines/qfn/"
    return ""


# --- scanning ---------------------------------------------------------------

def iter_source_files(root: Path, exts, skip_dirs=SKIP_DIRS):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        if rel_dir == ".":
            rel_dir = ""
        for fn in sorted(filenames):
            if fn.endswith(exts):
                rel = f"{rel_dir}/{fn}" if rel_dir else fn
                yield rel


def read_text(path: Path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def resolve_include(inc: str, includer: str, basename_index, root: Path):
    """-> (target repo-relative path or None, how); how is relative/root/
    fallback/ambiguous/unresolved.  The target is spelled the tree's own way -
    repo-relative with slashes (os.path.normpath hands back the platform's
    separator on Windows, and cpp_layer matches its rules on slashes: a
    backslashed target matched no layer, and the edge was silently dropped)."""
    cand = os.path.normpath(os.path.join(os.path.dirname(includer), inc)).replace(os.sep, "/")
    if not cand.startswith("..") and (root / cand).is_file():
        return cand, "relative"
    for r in CPP_INCLUDE_ROOTS:
        cand = (os.path.normpath(os.path.join(r, inc)) if r else os.path.normpath(inc)).replace(os.sep, "/")
        if not cand.startswith("..") and (root / cand).is_file():
            return cand, "root"
    matches = basename_index.get(os.path.basename(inc), [])
    if len(matches) == 1:
        return matches[0], "fallback"
    if len(matches) > 1:
        tree = includer_tree(includer)
        same = [m for m in matches if tree and m.startswith(tree)]
        if len(same) == 1:
            return same[0], "fallback"
        return None, "ambiguous"
    return None, "unresolved"


def scan_cpp(root: Path, result: ScanResult):
    files = list(iter_source_files(root, CPP_SOURCE_EXTS))
    result.cpp_files = len(files)
    basename_index = {}
    for rel in files:
        basename_index.setdefault(os.path.basename(rel), []).append(rel)
    for rel in files:
        layer = cpp_layer(rel)
        if layer is None:
            continue
        for lineno, line in enumerate(read_text(root / rel), 1):
            m = INCLUDE_RE.match(line)
            if not m:
                continue
            result.includes_seen += 1
            target, how = resolve_include(m.group(1), rel, basename_index, root)
            if target is None:
                if how == "ambiguous":
                    result.includes_ambiguous += 1
                else:
                    result.includes_unresolved += 1
                continue
            tlayer = cpp_layer(target)
            if tlayer is None:
                continue
            if CPP_LAYER_ORDER.index(layer) > CPP_LAYER_ORDER.index(tlayer):
                result.violations.append(
                    Violation("include", layer, tlayer, rel, lineno, target))


def scan_py(root: Path, result: ScanResult):
    registry = build_module_registry(root)
    files = list(iter_source_files(root, (".py",)))
    result.py_files = len(files)
    for rel in files:
        layer = py_layer(rel)
        if layer is None:
            continue
        for lineno, line in enumerate(read_text(root / rel), 1):
            mi = PY_IMPORT_RE.match(line)
            mf = None if mi else PY_FROM_RE.match(line)
            if mi:
                # `import a, b` and `import a as x, b`: every name on the line
                # is a module this file imports, not just the first one.
                names = []
                for part in mi.group(1).split("#", 1)[0].split(","):
                    tok = part.strip().split()
                    if tok and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", tok[0]):
                        names.append(tok[0])
            elif mf:
                names = [mf.group(1)]
            else:
                continue
            for name in names:
                result.imports_seen += 1
                head = name.split(".", 1)[0]
                mlayer = registry.get(head)
                if mlayer is None:
                    continue    # stdlib or third-party: not this tree's layering
                result.imports_in_tree += 1
                if mlayer not in PY_ALLOWED[layer]:
                    result.violations.append(
                        Violation("import", layer, mlayer, rel, lineno, name))


def scan_tree(root: Path) -> ScanResult:
    result = ScanResult()
    scan_cpp(root, result)
    scan_py(root, result)
    return result


# --- output -----------------------------------------------------------------

def print_rules():
    print("layer map (ref/ARCH-saguaro.md section 0: dependency direction is")
    print("strictly downward; config, obs, artifact are leaves; no runtime")
    print("module includes models/; section 16 keeps the server self-contained)")
    print()
    print("C++ layers, top to bottom (a file may include its own layer or a")
    print("lower one; an implementation file - .cpp .cc .cu .c .mm .m - whose")
    print("name starts with test_ or ends in _test, _parity, _bench or")
    print("_stress is the tests layer wherever it lives; headers are")
    print("classified by directory alone):")
    for i, layer in enumerate(CPP_LAYER_ORDER):
        print(f"  {i}. {layer}")
    print()
    print("  path prefixes, first match wins:")
    for prefix, layer in CPP_DIR_RULES:
        print(f"    {prefix:<42} {layer}")
    print()
    print("Python layers; an import may name a module of any layer its row")
    print("lists (module name -> layer: serve -> server, strata_control ->")
    print("engine, tools/*.py and tools/* packages -> tools, root *.py ->")
    print("root; anything else is stdlib or third-party and not checked):")
    for layer in ("tests", "root", "tools", "server", "engine"):
        print(f"  {layer:<8} may import: {', '.join(PY_ALLOWED[layer])}")
    print()
    print("  path prefixes, first match wins (test_*.py is tests anywhere):")
    for prefix, layer in PY_DIR_RULES:
        print(f"    {prefix:<42} {layer}")
    print("    (top-level *.py)".ljust(45) + " root")


def report(result: ScanResult, detail: bool):
    print(f"layering lint (warn-only, exit 0 always): {result.cpp_files} C++ files "
          f"({result.includes_seen} quoted includes), {result.py_files} Python files "
          f"({result.imports_in_tree} in-tree imports of {result.imports_seen})")
    print(f"includes not resolvable in the tree: {result.includes_unresolved} "
          f"(skipped), ambiguous basename: {result.includes_ambiguous} (skipped)")
    counts = result.counts()
    if not counts:
        print("violated edges: none")
        return
    print("violated edges (from -> to: sites):")
    for (from_layer, to_layer), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {from_layer} -> {to_layer}: {n}")
    print(f"total: {len(counts)} edge classes, {len(result.violations)} sites")
    if detail:
        print("details:")
        for v in sorted(result.violations, key=lambda v: (v.from_layer, v.to_layer, v.src, v.line)):
            print(f"  {v.from_layer} -> {v.to_layer} [{v.kind}] "
                  f"{v.src}:{v.line} -> {v.target}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the ARCH layering lint (warn-only)")
    ap.add_argument("root", nargs="?", default=None,
                    help="the tree to scan (default: the checkout this script lives in)")
    ap.add_argument("--detail", action="store_true", help="list every violated site")
    ap.add_argument("--rules", action="store_true", help="print the layer table and exit")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    if args.rules:
        print_rules()
        return 0
    report(scan_tree(root), args.detail)
    return 0    # warn-only: exit 0 always


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:    # warn-only means exit 0 even on a lint's own error
        print(f"layering.py: error, warn-only so exiting 0: {e}", file=sys.stderr)
        sys.exit(0)