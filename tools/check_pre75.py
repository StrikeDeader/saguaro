"""tools/check_pre75.py - the sources of the engines offered on Pascal must not call an sm_70+ device intrinsic in a
line a pre-sm_70 CUDA pass compiles.  1.2.5 shipped with saguaro-ik2 not building for sm_61: upstream's two-GPU
mailbox wait called __nanosleep (sm_70+) with no arch guard (src/ik2/ik2_kernels.cu, fixed in 1a4b5a427 by guarding
it like src/ik2/ik2_off.cu); GitHub's runners cannot build CUDA for sm_61, so this reads the sources instead.

    python tools/check_pre75.py [repo]      # exit 1 and the file:line of each offender

The scanned set is the CMakeLists.txt targets the Pascal builds compile - saguaro-ik2 (and the ik2_kernels library it
links) and saguaro-ling with its CUDA tests ling_kernels_test / ling_mixed_gu_test / ling_mv_heads_parity_test (and the
maya_kernels / maya_kernels_cpu libraries they link) and maya-ds4 / saguaro-ds4 (saguaro.py's DS4_MIN_CC, Pascal
on again since 1.2.8 P3, with its linked libraries) from the root CMakeLists.txt, and from engines/qfn/CMakeLists.txt
strata / saguaro_kq / saguaro_kq_tab (qfn_engine's build targets) plus every test executable that file defines
(SAGUARO_BUILD_TESTS defaults ON where tests/ and bench/micro exist, so a default Pascal build compiles them -
sm61-nanosleep-test #4: the scan used to cover only the three library targets) - each target's .cu sources and the
.cu / .cuh files they pull in through #include "...".

Each file is read as the CUDA device pass of a Pascal card sees it: #if / #ifdef / #elif chains evaluated with
__CUDA_ARCH__ = 610 and the build's own macros (SAGUARO_PRE75_BUILD for engines/qfn, SAGUARO_IK2_PASCAL for src/ik2,
MAYA_DS4_IQ_ONLY / DS4_IQ_MIN_FORMS / MAYA_LING_SWIGLU for the saguaro-ling targets, nothing for maya-ds4 - each is
what those builds define), the file's own #defines tracked, HIP-only blocks (#ifdef MAYA_USE_HIP) and host-only blocks
(#ifndef __CUDA_ARCH__) not compiled.  A file two tiers both compile is read under each of their worlds.  An offender is a compiled line that calls __nanosleep,
a wmma tensor-core function, __reduce_*_sync (sm_80) or __match_*_sync (sm_70), uses cooperative-groups grid sync,
or holds inline asm whose PTX contains mma.sync / wgmma / ldmatrix / cp.async.  A guard that stops the pre-700
compile - #if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 (the house form), a >= 750 / >= 800 branch, the
#else of a SAGUARO_PRE75_BUILD block, a HIP-only or host-only block - clears it.  The check is about the Pascal
(sm_61) compile; per-arch guards for sm_70 / sm_75 stays (e.g. cp.async behind >= 800) are that build's own affair.
The engines offered on compute capability 6.0 (Tesla P100: engines/qfn, saguaro-ik2) are read a second time with
__CUDA_ARCH__ = 600, where a raw __dp4a call (6.1+) is an offender too - engines/qfn goes through STRATA_DP4A
(include/saguaro_qfn/kernels/dp4a.hpp: the bit-exact VMAD form below 6.1).
Known offenders that stay are listed in EXCEPTIONS with their reason.  No GPU, no CUDA toolkit: it reads the sources.
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

# (name, code-line pattern, why) - what a compiled line must not contain
INTRINSICS = (
    ("__nanosleep", r"\b__nanosleep\s*\(", "sm_70+"),
    ("wmma", r"\bwmma::|\bnvcuda::wmma\b|\b(?:load_matrix_sync|store_matrix_sync|fill_fragment|mma_sync)\s*\(",
     "sm_70+"),
    ("__reduce_*_sync", r"\b__reduce_\w*_sync\s*\(", "sm_80"),
    ("__match_*_sync", r"\b__match_\w*_sync\s*\(", "sm_70"),
    ("grid sync", r"\bthis_grid\s*\(\s*\)|\bgrid\.sync\s*\(", "sm_70 (cooperative groups)"),
)
# the PTX an sm_61 ptxas refuses: matched inside an asm statement's own text (up to its closing ');')
PRE75_PTX = re.compile(r"\b(?:mma\.sync|wgmma|ldmatrix|cp\.async)")

# (file, name) -> why this one stays.  Empty on a clean tree; every entry needs a reason.
EXCEPTIONS = {
}

# what each build's Pascal pass defines on the command line (cmake/hip_backend aside: this reads the CUDA pass)
WORLD_IK2 = {"__CUDA_ARCH__": "610", "SAGUARO_IK2_PASCAL": "1"}   # (saguaro-ik2: CUDA archs 60 up)
WORLD_QFN = {"__CUDA_ARCH__": "610", "SAGUARO_PRE75_BUILD": "1"}   # (strata's Pascal / Volta tier defines it)
WORLD_LING = {"__CUDA_ARCH__": "610", "MAYA_DS4_IQ_ONLY": "1", "DS4_IQ_MIN_FORMS": "1",
              "MAYA_LING_SWIGLU": "1"}   # (saguaro-ling and its CUDA tests' target_compile_definitions)
WORLD_DS4 = {"__CUDA_ARCH__": "610"}   # (maya-ds4's Pascal pass defines nothing on the command line, 1.2.8 P3)
# the sm_60 (Tesla P100, GP100) pass of the engines offered on compute capability 6.0 (families.qfn / families.ik2 MIN_CC 60):
# besides the sm_70+ list, a raw __dp4a (6.1+) is an offender there - go through STRATA_DP4A (dp4a.hpp's VMAD form)
WORLD_QFN60 = {"__CUDA_ARCH__": "600", "SAGUARO_PRE75_BUILD": "1"}
WORLD_IK2_60 = {"__CUDA_ARCH__": "600", "SAGUARO_IK2_PASCAL": "1"}
RAW_DP4A = re.compile(r"\b__dp4a\s*\(")

QFN_TARGETS = ("strata", "saguaro_kq", "saguaro_kq_tab")   # (qfn_engine's BUILD_COMMAND target list)
IK2_TARGETS = ("saguaro-ik2",)                            # (pulls ik2_kernels in through its link line)
# (the engine and the three CUDA tests of its block, sm_61 included: each pulls its linked libraries' sources in too)
LING_TARGETS = ("saguaro-ling", "ling_kernels_test", "ling_mixed_gu_test", "ling_mv_heads_parity_test")
DS4_TARGETS = ("maya-ds4",)   # (the target's name; the program is saguaro-ds4: pulls in maya_kernels /
                              #  maya_kernels_cpu / maya_spec through its link line)


# -------------------------------------------------------------------------------------------- CMakeLists.txt
def cmake_commands(text: str):
    """(name, arguments) of every CMake command as text: comments outside quotes dropped, quoted strings blanked
    (they hold unbalanced brackets - engines/qfn's messages do), a command's arguments joined across its lines."""
    out, buf, depth, name, q = [], [], 0, None, None   # (q: the quote a string opened on an earlier line)
    for line in text.split("\n"):
        stripped = []
        i, n = 0, len(line)
        while i < n:
            c = line[i]
            if q:
                if c == "\\":
                    i += 2
                    continue
                if c == q:
                    q = None
                i += 1
                continue
            if c == "#":
                break
            if c in "\"'":
                q = c
                stripped.append(" ")
                i += 1
                continue
            stripped.append(c)
            i += 1
        s = "".join(stripped)
        if depth == 0:
            m = re.match(r"\s*([A-Za-z_]\w*)\s*\(", s)
            if not m:
                continue
            name, rest = m.group(1).lower(), s[m.end():]
            depth = 1 + rest.count("(") - rest.count(")")
            buf = [rest]
            if depth <= 0:
                out.append((name, buf[0].rstrip(") ")))
                depth, name = 0, None
            continue
        depth += s.count("(") - s.count(")")
        buf.append(s)
        if depth <= 0:
            out.append((name, " ".join(buf).rstrip(") ")))
            depth, name = 0, None
    return out


IS_PATH = re.compile(r"^(?:src|tests|bench|third_party|include)/[\w./+-]+\.\w+$")


def cmake_target_sources(text: str, targets) -> set:
    """The source paths of the named targets and of every library target they link: add_library / add_executable /
    target_sources with the set() / list(APPEND) variables holding sources followed (as tools/maya_changed.py reads
    the same files; the commands come from cmake_commands, which the qfn CMakeLists.txt's bracketed strings need)."""
    src, link, var = {}, {}, {}

    def paths(arg: str):
        out = []
        for a in arg.split():
            m = re.fullmatch(r"\$\{(\w+)\}", a)
            if m:
                out += var.get(m.group(1), [])
            elif IS_PATH.match(a):
                out.append(a)
        return out

    for name, argstr in cmake_commands(text):
        args = argstr.split()
        if not args:
            continue
        if name == "set":
            got = paths(" ".join(args[1:]))
            if got:
                var[args[0]] = var.get(args[0], []) + got if "${" + args[0] + "}" in argstr else got
        elif name == "list" and len(args) > 2 and args[0].upper() == "APPEND":
            var[args[1]] = var.get(args[1], []) + paths(" ".join(args[2:]))
        elif name in ("add_executable", "add_library", "target_sources"):
            if args[0] not in src and not IS_PATH.match(args[0]):
                src[args[0]] = []
            if args[0] in src:
                src[args[0]] += paths(" ".join(args[1:]))
        elif name == "target_link_libraries":
            link.setdefault(args[0], []).extend(a for a in args[1:] if re.fullmatch(r"[\w-]+", a))
    found, seen, todo = set(), set(), list(targets)
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.add(t)
        found.update(src.get(t, []))
        todo += [x for x in link.get(t, []) if x in src]
    return found


def named_cuda_targets(text: str):
    """The add_executable / add_library / target_sources target names whose own source list names a .cu file directly:
    engines/qfn's CUDA tests, parity and bench targets.  QFN_TARGETS names the engine's build targets, not these, so an
    sm_70+ call in one was found only by a full build (sm61-nanosleep-test 4).  A file no target lists is not picked up."""
    out = set()
    for name, argstr in cmake_commands(text):
        args = argstr.split()
        if name in ("add_executable", "add_library", "target_sources") and args and not IS_PATH.match(args[0]):
            if any(IS_PATH.match(s) and s.endswith(".cu") for s in args[1:]):
                out.add(args[0])
    return out


# ------------------------------------------------------------------------------------------------ the include scan
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def include_closure(start: set, bases) -> set:
    """start plus every .cu / .cuh reachable through #include "..." (the house scan of tools/maya_changed.py, kept to
    the device sources; `bases(rel)` names the directories an include of that file can name)."""
    out, todo = set(), list(start)
    while todo:
        rel = todo.pop()
        if rel in out:
            continue
        out.add(rel)
        f = Path(rel)
        if not f.is_file():
            continue
        for inc in INCLUDE.findall(f.read_text(encoding="utf-8", errors="replace")):
            for base in bases(rel):
                c = Path(base) / inc
                if c.is_file() and c.suffix in (".cu", ".cuh"):
                    todo.append(c.as_posix())
                    break
    return out


def cuda_files(root: Path) -> dict:
    """{file: the macro worlds that file's Pascal pass is compiled with}, both engine trees of `root`; a file two
    tiers compile appears under both worlds and is read under each."""
    files = {}

    def note(paths, world):
        for rel in paths:
            worlds = files.setdefault(rel, [])
            if world not in worlds:
                worlds.append(world)

    root_cm = root / "CMakeLists.txt"
    if root_cm.exists():
        text = root_cm.read_text(encoding="utf-8", errors="replace")
        subdirs = sorted(p.as_posix() for p in (root / "src").glob("*") if p.is_dir()) if (root / "src").is_dir() else []

        def bases_root(rel):
            return [str(Path(rel).parent), (root / "include").as_posix(), (root / "src").as_posix(), *subdirs]
        for targets, world in ((IK2_TARGETS, WORLD_IK2), (IK2_TARGETS, WORLD_IK2_60), (LING_TARGETS, WORLD_LING),
                               (DS4_TARGETS, WORLD_DS4)):
            got = {rel for rel in cmake_target_sources(text, targets)
               if rel.endswith((".cu", ".cuh")) and (root / rel).is_file()}
            note((Path(rel).resolve().relative_to(root.resolve()).as_posix()
                  for rel in include_closure({(root / rel).as_posix() for rel in got}, bases_root)), world)
    qfn = root / "engines" / "qfn"
    qfn_cm = qfn / "CMakeLists.txt"
    if qfn_cm.exists():
        qfn_text = qfn_cm.read_text(encoding="utf-8", errors="replace")
        # (sm61-nanosleep-test #4: the test executables engines/qfn's CMakeLists defines are scanned too -
        #  SAGUARO_BUILD_TESTS defaults ON where tests/ and bench/micro exist, so a default Pascal build
        #  compiles them; the target list is read from the file, so a new test target is covered the day it
        #  lands.  An add_executable whose source is behind an EXISTS guard the tree does not meet simply
        #  contributes no readable file.)
        test_targets = sorted({a.split()[0] for cname, a in cmake_commands(qfn_text)
                               if cname == "add_executable" and a.split() and not IS_PATH.match(a.split()[0])})
        got = {rel for rel in cmake_target_sources(qfn_text, set(QFN_TARGETS) | set(test_targets) | named_cuda_targets(qfn_text))
               if rel.endswith((".cu", ".cuh")) and (qfn / rel).is_file()}
        subdirs = sorted(p.as_posix() for p in (qfn / "src").glob("*") if p.is_dir()) if (qfn / "src").is_dir() else []

        def bases_qfn(rel):
            return [str(Path(rel).parent), (qfn / "include").as_posix(), (qfn / "src").as_posix(),
                    *subdirs, qfn.as_posix()]
        closure = [Path(rel).resolve().relative_to(root.resolve()).as_posix()
                   for rel in include_closure({(qfn / rel).as_posix() for rel in got}, bases_qfn)]
        note(closure, WORLD_QFN)
        note(closure, WORLD_QFN60)
    return files


# ------------------------------------------------------------------------------------------------ the reading
# the source with comments and string/char literals blanked, newlines kept - as tools/check_hip_compat.py reads it
def strip_comments_and_strings(text: str) -> str:
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(" ")
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


ASM = re.compile(r"\b(asm|__asm__)\s*(volatile\s*|__volatile__\s*)?\(")


def raw_asm_text(lines: list, no: int) -> str:
    """the raw text of the asm statement starting on line `no` (1-based), up to its closing ');'"""
    out = []
    for k in range(no - 1, min(len(lines), no + 12)):
        out.append(lines[k])
        if ");" in lines[k]:
            break
    return "\n".join(out)


def eval_if(expr: str, macros: dict) -> bool:
    """a #if expression under `macros` (object-like defines; an unknown name is 0, as the preprocessor has it).
    __has_include(...) is the host's header probe - a CUDA header the CUDA-only block needs is there for the
    device pass too, so its argument counts as present (the line stays compiled and visible)."""
    e = re.sub(r"__has_include\s*\([^()]*\)", " 1 ", expr)
    e = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)",
               lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0", e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: macros.get(m.group(1), "0") if m.group(1) not in ("and", "or", "not")
               else m.group(1), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"(\d+)[uUlL]+\b", r"\1", e)
    try:
        with warnings.catch_warnings():       # (a mangled expression: an eval SyntaxWarning is noise, not a finding)
            warnings.simplefilter("ignore")
            return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:  # noqa: BLE001 - an expression this does not read: counted as compiled
        return True


def compiled_lines(text: str, world: dict):
    """(line number, code) for each line an sm_61 CUDA device pass compiles: #if / #ifdef / #elif chains evaluated
    under `world`, with the file's own object-like #defines / #undefs tracked (the walker of check_hip_compat's
    device_lines over that world - a HIP-only or host-only or >= 700 branch drops out, and so does its code)."""
    macros = dict(world)
    stack = []   # per open #if: [this branch taken, some branch taken, the enclosing on]
    on = True
    for no, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)", s)
        if m:
            d, rest = m.group(1), m.group(2).strip()
            if d in ("ifdef", "ifndef", "if"):
                c = (rest.split()[0] in macros) if d == "ifdef" and rest else \
                    (rest.split()[0] not in macros) if d == "ifndef" and rest else eval_if(rest, macros)
                stack.append([on and c, c, on])
                on = on and c
            elif d == "elif" and stack:
                t, any_, outer = stack[-1]
                c = not any_ and eval_if(rest, macros)
                stack[-1] = [outer and c, any_ or c, outer]
                on = outer and c
            elif d == "else" and stack:
                t, any_, outer = stack[-1]
                stack[-1] = [outer and not any_, True, outer]
                on = outer and not any_
            elif d == "endif" and stack:
                on = stack.pop()[2]
            elif d == "define" and on:
                mm = re.match(r"(\w+)(\s+(.*))?$", rest)
                if mm and "(" not in rest.split()[0]:
                    macros[mm.group(1)] = (mm.group(3) or "1").strip()
            elif d == "undef" and on and rest:
                macros.pop(rest.split()[0], None)
            continue
        if on:
            yield no, line


def offenders(rel: str, text: str, world: dict) -> list:
    """[(line, name, what)] for each sm_70+ intrinsic the file's Pascal compile reaches (and, in an sm_60 world, each
    raw __dp4a: GP100 has no dp4a, so a call that does not go through STRATA_DP4A fails the sm_60 build)."""
    stripped = strip_comments_and_strings(text)
    lines = text.split("\n")
    found = []
    sm60 = world.get("__CUDA_ARCH__") == "600"
    for no, line in compiled_lines(stripped, world):
        if sm60 and RAW_DP4A.search(line):
            found.append((no, "__dp4a", "raw __dp4a (sm_61+; sm_60 has none - use STRATA_DP4A)"))
            continue
        for name, pat, why in INTRINSICS:
            if re.search(pat, line):
                found.append((no, name, f"{name} ({why})"))
                break
        else:
            if ASM.search(line) and PRE75_PTX.search(raw_asm_text(lines, no)):
                found.append((no, "inline PTX",
                              "inline PTX needing sm_70+ / sm_80 (mma.sync / wgmma / ldmatrix / cp.async)"))
    return found


def check(root: Path) -> list:
    """[(file, line, name, what)] an sm_61 CUDA compile of the Pascal-tier engines would not get through."""
    bad, seen = [], set()
    for rel, worlds in sorted(cuda_files(root).items()):
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        for world in worlds:
            for no, name, what in offenders(rel, text, world):
                if (rel, name) not in EXCEPTIONS and (rel, no, name) not in seen:
                    seen.add((rel, no, name))
                    bad.append((rel, no, name, what))
    return bad


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    bad = check(root)
    for rel, no, _name, what in bad:
        if _name == "__dp4a":
            print(f"{rel}:{no}: {what} in what an sm_60 (Tesla P100) CUDA pass compiles - call STRATA_DP4A "
                  f"(include/saguaro_qfn/kernels/dp4a.hpp) or guard it with __CUDA_ARCH__ >= 610")
        else:
            print(f"{rel}:{no}: {what} in what an sm_61 (Pascal) CUDA pass compiles - guard it with "
                  f"#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700, as src/ik2/ik2_off.cu does")
    if not bad:
        files = cuda_files(root)
        print(f"check_pre75: {len(files)} CUDA source(s) of the Pascal-tier engines (saguaro-ik2, saguaro-ling and its "
              f"CUDA tests, saguaro-ds4, engines/qfn and its CUDA tests) - every sm_70+ intrinsic sits in a guard the "
              f"sm_61 pass does not compile, and the sm_60 pass of engines/qfn and saguaro-ik2 calls no raw __dp4a")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
