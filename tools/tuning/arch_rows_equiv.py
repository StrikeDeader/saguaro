#!/usr/bin/env python3
"""tools/tuning/arch_rows_equiv.py - the per-arch rows' equivalence proof (1.4 P6 item 6, started
early: PLAN-p6-arch-rows: "The resolved value for EVERY (arch, key) pair must be identical before
and after ... Do not change any value").

The proof is old versus new, compiled and run, not a re-reading of either side:

  * the OLD lookups are the pre-change sources of engines/qfn/src/core/nv_defaults.cpp,
    arch_defaults.cpp and src/ds4/ds4_arch_defaults.cpp, extracted from git at the pinned base
    revision BASE (the tree state before the rows landed);
  * the NEW lookups are the tree's - the ones that read include/saguaro/config/arch_rows_generated.hpp
    (generated from runtime/tuning/*.toml by tools/gen_tuning_table.py);
  * tools/tuning/arch_rows_equiv_driver.cpp is compiled over each and run over the plan's
    enumeration - every compute capability sm_60..sm_129 (a superset of sm_60..sm_120), every
    gcnArchName AMD ships from gfx900 to gfx1201 plus the table targets' feature-suffixed forms plus
    the over-match traps, and the Metal-ish inputs (the apple classes, empty, null - a Metal device
    resolves no row, as today) - through every pass: the default environment, each of the tables'
    eleven off switches alone =0 and alone =1, and SAGUARO_EMULATE_CC=75/86;
  * the two stdout dumps must be byte-identical, and every row's resolved pairs must equal the TOML
    row's values (the generated table carries the TOML, and the TOML carries the old tables).

Any mismatch prints the first differing line and exits 1.  The equivalence table (one line per row)
and the summary go to stdout; the dumps stay under scratch/arch_rows_equiv/.

    python3 tools/tuning/arch_rows_equiv.py

CPU only: the driver calls the *_default_env lookups, never a GPU, never the engine.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import gen_tuning_table as GT  # noqa: E402  the rows' source data (runtime/tuning/*.toml), for the table

# The tree state before the rows landed: the int-14b review commit, the base this plan started from.
BASE = "8136ddd99080d235aed6b12d7c31070089edbab7"

OLD_SOURCES = {
    "old_nv_defaults.cpp": "engines/qfn/src/core/nv_defaults.cpp",
    "old_arch_defaults.cpp": "engines/qfn/src/core/arch_defaults.cpp",
    "old_ds4_arch_defaults.cpp": "src/ds4/ds4_arch_defaults.cpp",
}
# The old sources compile against these; if any of them changed since BASE the proof's premise is
# broken (the old code would not be the old code's code) and the script stops.
UNCHANGED_HEADERS = (
    "engines/qfn/include/saguaro_qfn/core/nv_defaults.hpp",
    "engines/qfn/include/saguaro_qfn/core/arch_defaults.hpp",
    "engines/qfn/include/saguaro_qfn/core/emulate.hpp",
    "engines/qfn/include/saguaro_qfn/kernels/gfx_arch.hpp",
    "src/ds4/ds4_arch_defaults.hpp",
)
DRIVER = Path("tools/tuning/arch_rows_equiv_driver.cpp")
WORK = Path("scratch/arch_rows_equiv")


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True)


def compile_side(cxx: str, out: Path, sources: list, extra_includes: list) -> None:
    cmd = [cxx, "-std=c++20", "-Wall", "-Wextra",
           "-I", "engines/qfn/include", "-I", "src/ds4", *extra_includes,
           "-o", str(out), str(DRIVER), *sources]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"compiling {out} failed:\n{proc.stderr}")


def parse_passes(text: str) -> dict:
    """The dump's passes: {pass label: {section line: [(key, value), ...]}}.  A section line is the
    dump's own header ("NV 8 6", "HIP gfx1151", "IGPU+ (null)" ...) - unique within a pass."""
    passes, cur_pass, cur_sec = {}, None, None
    for line in text.splitlines():
        if line.startswith("PASS "):
            cur_pass = line[len("PASS "):]
            passes[cur_pass] = {}
            cur_sec = None
        elif line.startswith("  "):
            key, _, value = line.strip().partition(" = ")
            passes[cur_pass][cur_sec].append((key, value))
        else:
            cur_sec = line
            passes[cur_pass][cur_sec] = []
    return passes


def section_for(lookup: str, target: str) -> str:
    if lookup == "nv":
        m, n = target[len("sm_"):], None
        return f"NV {int(m) // 10} {int(m) % 10}"
    if lookup == "arch":
        return f"HIP {target}"
    if lookup == "igpu":
        return f"IGPU+ {target}"
    if lookup == "cuda":
        return f"DS4C {int(target[3:]) // 10} {int(target[3:]) % 10}"
    if lookup == "hip":
        return f"DS4H {target}"
    raise ValueError(lookup)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a = ap.parse_args(argv)

    # The base must be reachable, and the headers the old sources compile against unchanged.
    git("rev-parse", "--verify", f"{BASE}^{{commit}}")
    diff = git("diff", "--quiet", BASE, "--", *UNCHANGED_HEADERS, check=False)
    if diff.returncode != 0:
        raise SystemExit(f"the lookups' headers changed since {BASE} - the old sources would not be "
                         f"the old code's code; the proof's premise is broken")

    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        raise SystemExit("no C++ compiler (c++ / g++) - the proof compiles both sides")

    WORK.mkdir(parents=True, exist_ok=True)
    old_sources = []
    for out_name, src in OLD_SOURCES.items():
        blob = git("show", f"{BASE}:{src}").stdout
        (WORK / out_name).write_bytes(blob)
        old_sources.append(str(WORK / out_name))

    compile_side(cxx, WORK / "equiv_old", old_sources, [])
    compile_side(cxx, WORK / "equiv_new",
                 ["engines/qfn/src/core/nv_defaults.cpp",
                  "engines/qfn/src/core/arch_defaults.cpp",
                  "src/ds4/ds4_arch_defaults.cpp"],
                 ["-I", "include"])

    runs = {}
    for side in ("old", "new"):
        proc = subprocess.run([str(WORK / f"equiv_{side}")], cwd=ROOT, env={}, capture_output=True)
        if proc.returncode != 0:
            raise SystemExit(f"equiv_{side} exited {proc.returncode}: {proc.stderr.decode(errors='replace')}")
        (WORK / f"dump_{side}.txt").write_bytes(proc.stdout)
        runs[side] = proc.stdout.decode()

    if runs["old"] != runs["new"]:
        old_lines = runs["old"].splitlines()
        new_lines = runs["new"].splitlines()
        for i, (o, n) in enumerate(zip(old_lines, new_lines)):
            if o != n:
                print(f"MISMATCH at line {i + 1}:\n  old: {o}\n  new: {n}", file=sys.stderr)
                break
        else:
            print(f"MISMATCH: the dumps differ in length ({len(old_lines)} vs {len(new_lines)} lines)",
                  file=sys.stderr)
        print(f"the dumps stay under {WORK}/", file=sys.stderr)
        return 1

    # The generator's own contract: the committed header is what the TOML gives.
    check = subprocess.run([sys.executable, "tools/gen_tuning_table.py", "--check"],
                           cwd=ROOT, capture_output=True, text=True)
    if check.returncode != 0:
        print(f"gen_tuning_table --check failed:\n{check.stderr}", file=sys.stderr)
        return 1

    old_passes = parse_passes(runs["old"])
    new_passes = parse_passes(runs["new"])

    # The table: one line per row - the target, its class, its off switch, the value count, and the
    # proof's two halves: old == new (the dumps are byte-identical, so per section too) and
    # new == the TOML row's values (the generated table carries the TOML).
    rows = GT.load_rows()
    print("Per-arch rows - the resolved value of every (target, key) pair, old vs new")
    print(f"old: git {BASE[:10]}  new: the tree (the generated table)")
    print()
    print(f"{'lookup':<6} {'target':<8} {'class':<11} {'off switch':<28} {'keys':>4}  old==new  new==TOML")
    failures = 0
    for family, row in rows:
        for target in row["targets"]:
            # The igpu rows resolve only with the set enabled; the =1 pass is theirs.
            pass_label = ("SAGUARO_IGPU_PROMPT_SET=1" if row["lookup"] == "igpu" else "default")
            sec = section_for(row["lookup"], target)
            want = list(row["values"].items())
            old_sec = old_passes[pass_label].get(sec)
            new_sec = new_passes[pass_label].get(sec)
            if old_sec is None or new_sec is None:
                print(f"{row['lookup']:<6} {target:<8} {row['class']:<11} "
                      f"{row['off_switch']:<28} MISSING SECTION {sec!r} in pass {pass_label!r}")
                failures += 1
                continue
            ok_old_new = old_sec == new_sec
            ok_toml = new_sec == want
            if not (ok_old_new and ok_toml):
                failures += 1
            print(f"{row['lookup']:<6} {target:<8} {row['class']:<11} {row['off_switch']:<28} "
                  f"{len(want):>4}  {'yes' if ok_old_new else 'NO':<8}  {'yes' if ok_toml else 'NO'}")
    print()

    # The summary: the passes and sections compared, the key union, the empty resolutions.
    passes = list(old_passes)
    sections = sum(len(p) for p in old_passes.values())
    off_passes = [p for p in passes if p.startswith("SAGUARO_")]
    emu_passes = [p for p in passes if p.startswith("EMULATE_CC")]
    keys = sorted({k for p in old_passes["default"].values() for k, _ in p})
    nonempty = sorted(sec for sec, pairs in old_passes["default"].items() if pairs)
    print(f"passes compared: {len(passes)} (default, {len(off_passes)} off-switch passes "
          f"({len(off_passes) // 2} switches x2), {len(emu_passes)} emulated-cc passes)")
    print(f"sections per pass: {sections // len(passes)}; key union: {len(keys)} keys")
    print(f"  {', '.join(keys)}")
    print(f"sections resolving non-empty (default pass): {len(nonempty)}")
    print(f"every other enumerated target (the cc's and gcnArchNames without a row, the Metal-ish "
          f"inputs) resolves empty in both - as today")
    if failures:
        print(f"FAIL: {failures} row(s) disagree", file=sys.stderr)
        return 1
    print("OK - every (arch, key) pair resolves the same before and after")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())