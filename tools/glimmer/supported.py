"""tools/glimmer/supported.py - the one source for Muse Glimmer's runnability verdict (REVIEW-RESULT F2,
manager decision 12-25: "the runtime decides, not a list").

A file runs here when every ggml tensor type in it is one THIS tree's loader AND kernels accept:
maya::ggml_type_name() names it, maya::block_geometry() gives it a block (the loader's own gate,
models/glimmer/loader/gguf_loader.hpp's unsupported_type_line - both must map), and
maya::kernels::supported() (include/saguaro/kernels/glimmer_linear.hpp - the capability query the CPU and the
CUDA / HIP backends gate on) takes it.  A type the kernels lack makes the file "not supported yet": listed,
never hidden, never selectable (PLAN item 2).

Two published lists read this verdict - tools/glimmer/all_quants.json's per-entry "runs" (the tree's state)
and tools/glimmer/models.json's "held_types" (the pack menu's gate).  This module derives the verdict from
the tree's own headers (the parses below), and probe_ids() cross-checks the parse against the compiled
supported() itself (a CPU-only g++ probe - no GPU, no engine).  tools/test_quant_tree.py's
GlimmerVerdictIsTheRuntime holds both lists to it; run as a script it prints the verdict per catalog entry
and exits 1 on any drift:

    python3 -m tools.glimmer.supported        (or: python3 tools/glimmer/supported.py)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "include" / "saguaro" / "kernels" / "glimmer_linear.hpp"
READER = ROOT / "include" / "saguaro" / "artifact" / "gguf_reader.hpp"
CATALOG = ROOT / "tools" / "glimmer" / "all_quants.json"
MENU = ROOT / "tools" / "glimmer" / "models.json"

PROBE_CPP = r"""
#include "saguaro/kernels/glimmer_linear.hpp"
#include "saguaro/artifact/gguf_reader.hpp"
#include <cstdio>
int main() {
    for (int t = 0; t < 64; ++t) {
        if (maya::kernels::supported(t)) std::printf("K %d\n", t);
        int be = 0, bb = 0;
        const char* n = maya::ggml_type_name((unsigned) t);
        if (n && n[0] != '?' && maya::block_geometry((unsigned) t, be, bb)) std::printf("L %d\n", t);
    }
    return 0;
}
"""


def _body(src: str, signature: str) -> str:
    """A function's body: from its signature's opening brace to the line's closing one."""
    i = src.index(signature)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += (src[k] == "{") - (src[k] == "}")
        if depth == 0:
            return src[j:k + 1]
    raise ValueError(f"{signature}: unbalanced braces")


def kernel_ids() -> set:
    """The ggml type ids maya::kernels::supported() takes (include/saguaro/kernels/glimmer_linear.hpp)."""
    body = _body(KERNELS.read_text(encoding="utf-8"), "inline bool supported(int type)")
    body = body.split("default:")[0]
    return {int(m) for m in re.findall(r"case\s+(\d+)", body)}


def type_names() -> dict:
    """{ggml id: type name} from maya::ggml_type_name's switch (include/saguaro/artifact/gguf_reader.hpp)."""
    body = _body(READER.read_text(encoding="utf-8"), "inline const char* ggml_type_name(uint32_t t)")
    return {int(i): n for i, n in re.findall(r"case\s+(\d+):\s*\n\s*return \"(\w+)\";", body)}


def loader_ids() -> set:
    """The ids the loader's gate maps: named AND block geometry (unsupported_type_line's own rule).  Case
    labels share bodies ("case 1: case 30:" -> one return), so every label of a group counts."""
    body = _body(READER.read_text(encoding="utf-8"), "inline bool block_geometry(uint32_t t")
    geometry, group = set(), []
    for line in body.splitlines():
        stripped = line.split("//")[0].strip()
        m = re.match(r"case\s+(\d+):", stripped)
        if m:
            if "return true" in stripped:          # a label and its body on one line
                group.append(int(m.group(1)))
                geometry.update(group)
                group = []
            else:
                group.append(int(m.group(1)))
        elif "return true" in stripped:
            geometry.update(group)
            group = []
    named = {i for i, n in type_names().items() if n != "?"}
    return geometry & named


def accepted_ids() -> set:
    """The verdict's source: the ids the loader AND the kernels of this tree accept."""
    return kernel_ids() & loader_ids()


def id_to_name() -> dict:
    return {i: n for i, n in type_names().items()}


def missing(types) -> list:
    """The type names this tree does NOT accept, from a file's per-category type lists (the catalog's "types")."""
    names = id_to_name()
    want = {t for group in (types or {}).values() for t in (group or [])}
    accepted = {names.get(i) for i in accepted_ids()}
    return sorted(t for t in want if t not in accepted)


def file_runs(types) -> bool:
    return not missing(types)


def _catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def _menu() -> dict:
    return json.loads(MENU.read_text(encoding="utf-8"))


def probe_ids() -> tuple:
    """(kernel ids, loader ids) from the COMPILED supported() / loader gate - the parse's cross-check.  A
    CPU-only g++ compile of a scratch probe (no GPU, no engine); None when no host compiler is installed."""
    cc = shutil.which("g++") or shutil.which("c++")
    if not cc:
        return None
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        src, exe = Path(d) / "supported_probe.cpp", Path(d) / "supported_probe"
        src.write_text(PROBE_CPP, encoding="utf-8")
        r = subprocess.run([cc, "-std=c++17", "-I", str(ROOT / "include"), str(src), "-o", str(exe)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"the probe did not compile: {r.stderr.strip()[:400]}")
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    k, l = set(), set()
    for line in out.splitlines():
        tag, _, n = line.strip().partition(" ")
        (k if tag == "K" else l).add(int(n))
    return k, l


def check() -> list:
    """Every drift between the runtime's verdict and the two published lists, one line each; [] when they agree.

    all_quants.json: each entry's cuda / hip verdict must be the type verdict ("yes" when every type in the
    file is accepted, "no" when the kernels lack one).  models.json's held_types: a held file the kernels
    now read (and that is not an mmproj - the model host serves no pictures in this release, a scope hold of
    its own) must be out; a held file a type the kernels still lack covers must stay in."""
    out = []
    accepted = accepted_ids()
    catalog = _catalog()
    for key, entry in (catalog.get("quants") or {}).items():
        miss = missing(entry.get("types"))
        want = "no" if miss else "yes"
        for backend in ("cuda", "hip"):
            got = (entry.get("runs") or {}).get(backend)
            if got != want:
                out.append(f"all_quants.json {key}: {backend} is {got!r}, the runtime's verdict is {want!r}"
                           + (f" (the kernels lack {', '.join(miss)})" if miss else ""))
    menu = _menu()
    held = {k: v for k, v in (menu.get("held_types") or {}).items() if not k.startswith("_")}
    quants = catalog.get("quants") or {}
    for repo, block in held.items():
        for path in (block.get("files") or {}):
            if path.split("/")[-1].startswith("mmproj"):
                continue                                    # (the text-only release's own hold, not a type's)
            types = _types_of(path, quants, block.get("repo", ""))
            if types is not None and file_runs(types):
                out.append(f"models.json held_types {repo}: {path} - every type in it is accepted by this "
                           "tree's loader and kernels; it belongs out of held_types")
    return out


def _types_of(path: str, quants: dict, repo: str):
    """A held file's type lists: the catalog entry of THIS repo whose quant name the file's stem carries (the
    repo must match - the same quant name can belong to two repos with different files), or the type the
    file's own name carries (BF16 / NVFP4) when no catalog entry names it (a drafter, a tower)."""
    stem = path.split("/")[-1].lower()
    for key, entry in quants.items():
        entry_repo, _, quant = key.partition(":")
        if entry_repo == repo and quant and quant.lower() in stem:
            return entry.get("types")
    for t in ("BF16", "NVFP4", "Q8_0", "Q4_K_M", "Q4_0"):
        if t.lower() in stem:
            return {"model": [t]}
    return None


def main() -> int:
    print(f"the runtime's verdict - accepted ggml ids ({len(accepted_ids())}): "
          + ", ".join(f"{i}={id_to_name().get(i, '?')}" for i in sorted(accepted_ids())))
    k, l = probe_ids()
    if k is None:
        print("probe: no host compiler - the parse stands alone")
    else:
        print(f"probe (compiled supported()): kernel {sorted(k)} == parse {sorted(kernel_ids())}: "
              f"{'ok' if k == kernel_ids() else 'DRIFT'}")
        print(f"probe (compiled loader gate):  loader {sorted(l)} == parse {sorted(loader_ids())}: "
              f"{'ok' if l == loader_ids() else 'DRIFT'}")
    drift = check()
    for line in drift:
        print("DRIFT:", line)
    print("CHECK:", "FAIL" if drift or (k is not None and (k != kernel_ids() or l != loader_ids()))
          else "OK - both lists agree with the runtime")
    return 1 if drift or (k is not None and (k != kernel_ids() or l != loader_ids())) else 0


if __name__ == "__main__":
    sys.exit(main())