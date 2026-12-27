#!/usr/bin/env python3
"""kernel_symbol_dup.py - fail when two static libraries one program links
define the same strong symbol (PLAN-kernel-names-143 step 3).

A static archive member is pulled only when it satisfies an undefined
symbol, so two libraries defining the same name do not error at link
time: whichever archive comes first wins silently.  That is how the CPU
backend's Glimmer entry points once shadowed the GPU ones (and vice
versa) in programs linking both maya_kernels_cpu and maya_kernels.

Usage: kernel_symbol_dup.py LIB1 LIB2 [LIB3 ...]

Reads each library with `nm -g --defined-only` and reports every symbol
defined with a strong type (T/D/B/R) in two or more of the libraries.
Weak symbols (W/V, e.g. DW.ref.__gxx_personality_v0 and libstdc++
weak instantiations) are not duplicates: the linker merges them.
Exits 1 on any duplicate, 0 when the libraries are disjoint, 2 on a
usage / tool error.
"""
import itertools
import shutil
import subprocess
import sys

STRONG = {"T", "D", "B", "R"}


def defined_symbols(lib):
    nm = shutil.which("nm")
    if not nm:
        sys.exit("kernel_symbol_dup: nm not found on PATH")
    out = subprocess.run([nm, "-g", "--defined-only", lib],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"kernel_symbol_dup: nm failed on {lib}: {out.stderr.strip()}")
    syms = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        # Two fields when nm prints no address (e.g. a shared object), three
        # with one; the type is always the field before the symbol.
        if len(parts) >= 2 and parts[-2] in STRONG:
            syms.add(parts[-1])
    return syms


def demangle(sym):
    filt = shutil.which("c++filt")
    if filt:
        out = subprocess.run([filt, sym], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    return sym


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: kernel_symbol_dup.py LIB1 LIB2 [LIB3 ...]")
    libs = argv[1:]
    per_lib = [(lib, defined_symbols(lib)) for lib in libs]
    for lib, syms in per_lib:
        print(f"{lib}: {len(syms)} strong defined symbols")
    duplicates = []
    for (lib_a, syms_a), (lib_b, syms_b) in itertools.combinations(per_lib, 2):
        for sym in sorted(syms_a & syms_b):
            duplicates.append((lib_a, lib_b, sym))
    if not duplicates:
        print(f"kernel_symbol_dup: no strong symbol defined in more than one of "
              f"{len(libs)} libraries")
        return 0
    print(f"kernel_symbol_dup: {len(duplicates)} strong symbol(s) defined twice:")
    for lib_a, lib_b, sym in duplicates:
        print(f"  {demangle(sym)}")
        print(f"      mangled: {sym}")
        print(f"      in {lib_a} and {lib_b}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
