#!/usr/bin/env python3
"""tools/check_qfn_dlcm.py - the build-tree check of the Pascal L1-caching flag's scope (GitHub #30, the 1.4.0
rc1 fix; the fix itself is the root CMakeLists.txt's per-target block).

Since beta.2 engines/qfn joins the top build with add_subdirectory, so a Pascal configure's global
`-Xptxas -dlcm=ca` append to CMAKE_CUDA_FLAGS - #212's P40 decode fix, measured on the Maya engines' GEMVs -
leaked into every CUDA target of the build, engines/qfn included: on two P40s the flag alone cost QFN ~5 %,
decode and prompt reads (p40_down_q6 80 -> 81 registers loses a block per SM).  1.3.x built QFN as an
ExternalProject and never got it.  The flag is now a per-target option of the Maya engines' targets - the ones
#212 measured - and of nothing else (docs/design/arch14/arch14-kernel-libs.md heads the per-target property).

This check reads a CONFIGURED build tree's own command database - `ninja -t commands`, what the plan names -
and asks of it:

  * a Pascal configure (CMAKE_CUDA_ARCHITECTURES names an sm_6x arch, native resolved through
    CMAKE_CUDA_ARCHITECTURES_NATIVE): every CUDA compile of every Maya target the build has carries
    -dlcm=ca, and saguaro-qfn's (the saguaro-qfn target's whole dependency closure - strata, saguaro_kq,
    saguaro_kq_tab and their inputs) carries none;
  * any other configure (sm_75 and newer): the flag is carried nowhere - not by the Maya targets, not by
    saguaro-qfn.

A Maya target the arch list filters out (mm3_engine / maya-hy4 need sm_70+, on a 61-only list for instance) is
absent from the database and named, not failed.  A build tree with no CUDA in it (no build.ninja,
MAYA_ENABLE_CUDA not on) SKIPs with exit 77, as the house's other checks do.  No compiler, no GPU, no build:
it reads the tree CMake and ninja already wrote.  Run by tools/ci/build_matrix.sh after each leg's configure
(the old leg is the Pascal one; the new leg the sm_75+ one), and by hand:

    python3 tools/check_qfn_dlcm.py <build-dir>      # exit 0 pass, 1 fail, 77 skip

The Maya target list is the root CMakeLists.txt's per-target foreach list; tools/test_check_qfn_dlcm.py pins
the two together (and pins the global append out of the CMakeLists).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

# the root CMakeLists.txt's per-target list (the foreach the Pascal flag is applied to) - the check's Maya set
MAYA_TARGETS = ("maya_core", "maya_kernels", "maya_engine", "maya_prefill", "maya", "maya-ds4", "mm3_engine",
                "maya-hy4", "ik2_kernels", "saguaro-ik2", "ik2_engine", "ling_engine", "saguaro-ling", "maya_mmq")
# the engines/qfn side: the saguaro-qfn custom target's closure is what the plan names; the three engine
# targets it depends on are checked beside it, so a flag on one of them shows even if the closure's shape moves
QFN_TARGETS = ("saguaro-qfn", "strata", "saguaro_kq", "saguaro_kq_tab")

FLAG = "-dlcm=ca"


def parse_cache(text: str) -> dict:
    """A CMakeCache.txt's entries as {name: value} (the `NAME:TYPE=VALUE` lines; comments and blanks skipped)."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "//" in line.split("=")[0]:
            continue
        m = re.match(r"([A-Za-z0-9_]+):[A-Z0-9]*=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def arch_list(cache: dict):
    """The build's resolved CMAKE_CUDA_ARCHITECTURES list, or (None, why) when it cannot be read: the word
    "native" / "all" / "all-major" resolves through the cache entry CMake itself writes beside it
    (CMAKE_CUDA_ARCHITECTURES_NATIVE etc.), as the root CMakeLists.txt's own qfn arch split reads it."""
    archs = cache.get("CMAKE_CUDA_ARCHITECTURES", "")
    if not archs:
        return None, "the cache names no CMAKE_CUDA_ARCHITECTURES"
    if archs in ("native", "all", "all-major"):
        # CMake's own cache names: native -> ..._NATIVE, all -> ..._ALL, all-major -> ..._ALL_MAJOR
        resolved = cache.get({"native": "CMAKE_CUDA_ARCHITECTURES_NATIVE",
                              "all": "CMAKE_CUDA_ARCHITECTURES_ALL",
                              "all-major": "CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR"}[archs], "")
        if not resolved:
            return None, f"CMAKE_CUDA_ARCHITECTURES={archs} and its resolved list is not in the cache"
        return resolved.split(";"), None
    return archs.split(";"), None


def is_pascal(archs) -> bool:
    """True when any arch of the list is Pascal (sm_60..sm_69, the -real/-virtual suffix stripped) - the root
    CMakeLists.txt's own test (`_base MATCHES "^6[0-9]$"`)."""
    for a in archs:
        base = re.split(r"-", a, maxsplit=1)[0]
        if re.match(r"^6[0-9]$", base):
            return True
    return False


def is_cuda_command(line: str) -> bool:
    """A compile line of the command database is a CUDA compile when it runs nvcc (the stamp launcher in front
    of it carries the path; the compiler's own name ends in nvcc)."""
    return "nvcc" in line


def has_flag(line: str) -> bool:
    return FLAG in line


def target_commands(build: Path, target: str, ninja: str):
    """(`ninja -t commands <target>`'s return code, its stdout's lines).  A target the build does not have
    (arch-filtered, or SAGUARO_QFN off) comes back non-zero with nothing on stdout."""
    p = subprocess.run([ninja, "-t", "commands", target], cwd=str(build), capture_output=True, text=True)
    return p.returncode, p.stdout.splitlines()


def check(build: Path, verbose: bool = True):
    """(exit code, the report's lines).  0 the flag sits where the fix puts it, 1 it does not, 77 the tree is
    no CUDA ninja build and there is nothing to ask."""
    lines = []
    cache_path = build / "CMakeCache.txt"
    if not (build / "build.ninja").is_file() or not cache_path.is_file():
        return 77, [f"check_qfn_dlcm: {build} is no configured ninja build tree - SKIP"]
    cache = parse_cache(cache_path.read_text(errors="replace"))
    if cache.get("MAYA_ENABLE_CUDA", "").upper() != "ON":
        return 77, [f"check_qfn_dlcm: {build} has no CUDA in it (MAYA_ENABLE_CUDA="
                    f"{cache.get('MAYA_ENABLE_CUDA', 'unset')}) - SKIP"]
    archs, why = arch_list(cache)
    if archs is None:
        return 77, [f"check_qfn_dlcm: cannot read the arch list - {why} - SKIP"]
    ninja = shutil.which("ninja") or shutil.which("ninja-build")
    if not ninja:
        return 77, ["check_qfn_dlcm: no ninja on PATH to ask for the command database - SKIP"]
    pascal = is_pascal(archs)
    lines.append(f"check_qfn_dlcm: {build}: arch {(';'.join(archs))} -> "
                 f"{'Pascal configure' if pascal else 'sm_70+ configure'}")
    fails = 0

    def side(name, targets, want_flag):
        nonlocal fails
        for t in targets:
            rc, cmds = target_commands(build, t, ninja)
            if rc != 0:
                lines.append(f"  {name} {t}: absent from the build (arch-filtered or not configured) - named")
                continue
            cuda = [c for c in cmds if is_cuda_command(c)]
            flagged = [c for c in cuda if has_flag(c)]
            if want_flag:
                if not cuda:
                    lines.append(f"  {name} {t}: no CUDA compile in its commands - nothing to carry the flag")
                elif flagged:
                    lines.append(f"  {name} {t}: {len(flagged)}/{len(cuda)} CUDA compile(s) carry {FLAG} - OK")
                else:
                    fails += 1
                    lines.append(f"  {name} {t}: FAIL - {len(cuda)} CUDA compile(s), none carries {FLAG}")
            else:
                if flagged:
                    fails += 1
                    lines.append(f"  {name} {t}: FAIL - {len(flagged)} of its {len(cuda)} CUDA compile(s) carry "
                                 f"{FLAG}, this configure must carry it nowhere")
                else:
                    lines.append(f"  {name} {t}: no {FLAG} in its {len(cuda)} CUDA compile(s) - OK")

    # the Maya engines: the flag on a Pascal configure (every CUDA compile of every target present), nowhere else
    side("maya", MAYA_TARGETS, want_flag=pascal)
    # engines/qfn: never carries it - a Pascal configure's saguaro-qfn closure is the issue #30 shape, and the
    # non-Pascal arm asks of it too (the flag is Pascal-only, so a sm_75+ tree carries it nowhere at all)
    side("qfn", QFN_TARGETS, want_flag=False)
    if fails:
        lines.append(f"check_qfn_dlcm: FAIL ({fails} target(s) out of place)")
        return 1, lines
    lines.append("check_qfn_dlcm: PASS")
    return 0, lines


def main(argv) -> int:
    if len(argv) != 2:
        print("usage: python3 tools/check_qfn_dlcm.py <build-dir>")
        return 64
    rc, lines = check(Path(argv[1]))
    for line in lines:
        print(line)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))