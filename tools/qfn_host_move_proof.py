#!/usr/bin/env python3
"""tools/qfn_host_move_proof.py - unit 1 of docs/design/QFN-ON-HOST.md moved main()'s load half out of
engines/qfn/src/program/generate.cpp into models/qfn/qfn_engine.cpp.  This compares every moved line with the line it
came from (`git show BASE:generate.cpp`), and what stayed in main() with what was there.

A local that outlives its step lives in LoadState, so its declaration line changed; UNDO turns such a line back into
the old text, and only the seams in SEAMS may differ beyond that.  Run from anywhere: exit 0 = every line accounted for."""
import difflib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "5b06db11f4"
GENERATE = "engines/qfn/src/program/generate.cpp"
# step -> (first, last) line of BASE's generate.cpp
STEPS = {"load_args": (1869, 3721)}
# (step, old text, new text): the differences that are not a state declaration
SEAMS = [
    ("load_args", "    Options o;\n", None),
    ("load_args", "    constexpr int64_t kSoloPinAhead", None),
    ("load_args", "    // SAGUARO_PCIE_BALANCE=1 (opt-in)", None),
]


def undo(line: str) -> str:
    """A state declaration back to the local it was."""
    line = re.sub(r"^(    .*?)& (\w+) = \*?state_\.\2\.emplace\(\);", r"\1 \2;", line)
    line = re.sub(r"^(    .*?)& (\w+) = state_\.\2\s*=", r"\1 \2 =", line)
    line = re.sub(r"^(    .*?)& (\w+) = state_\.\2;", r"\1 \2;", line)
    return line


def norm(line: str) -> str:
    return re.sub(r"\s+", " ", line).replace("* ", "*").replace(" *", "*").rstrip()


def main() -> int:
    old = subprocess.run(["git", "show", f"{BASE}:{GENERATE}"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.splitlines()
    eng = (ROOT / "models/qfn/qfn_engine.cpp").read_text().splitlines()
    gen = (ROOT / GENERATE).read_text().splitlines()
    bad = 0
    for step, (a, b) in STEPS.items():
        s = next(i for i, l in enumerate(eng) if l.startswith(f"int QfnEngine::{step}("))
        e = next(i for i in range(s, len(eng)) if eng[i] == "}")
        new, was = eng[s + 1:e], old[a - 1:b]
        changed = seams = 0
        sm = difflib.SequenceMatcher(None, was, new, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace" and i2 - i1 == j2 - j1 and all(
                    norm(undo(n)) == norm(o) for o, n in zip(was[i1:i2], new[j1:j2])):
                changed += i2 - i1
                continue
            text = "\n".join(was[i1:i2])
            if tag == "insert" and (j1 == 0 or j2 == len(new)):
                continue                       # the step's own first and last lines (rebinds, the hand-off)
            if any(st == step and k.rstrip("\n") in text for st, k, _ in SEAMS):
                seams += 1
                print(f"  seam {step} old :{a + i1}-:{a + i2 - 1}")
                for l in was[i1:i2]:
                    print(f"    - {l}")
                for l in new[j1:j2]:
                    print(f"    + {l}")
                continue
            bad += 1
            print(f"  NOT ACCOUNTED {step} {tag} old :{a + i1}-:{a + i2 - 1}")
            for l in was[i1:i2][:12]:
                print(f"    - {l}")
            for l in new[j1:j2][:12]:
                print(f"    + {l}")
        print(f"{step}: old :{a}-:{b}, {b - a + 1} lines; {changed} state declarations, {seams} seams")
    last = max(b for _, b in STEPS.values())
    rest = old[last:]
    if gen[-len(rest):] == rest:
        print(f"main() after the load: old :{last + 1}-:{len(old)}, {len(rest)} lines identical")
    else:
        bad += 1
        print("NOT ACCOUNTED: main() after the load differs")
    print("FAIL" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
