"""tools/check_win_macros.py - the Windows build must compile: no identifier may be a Windows SDK macro word.

GitHub #31 (v1.3.13): the Windows CUDA 12.8 / sm_61 / clang-cl build stopped on six errors - `far`
(engines/qfn/include/saguaro_qfn/core/read_backing.hpp) and `small`
(engines/qfn/include/saguaro_qfn/program/admit_first.hpp): windef.h defines `far` / `near`, rpcndr.h defines
`#define small char`, and a Windows TU that has seen windows.h before those headers replaces every use of the
macro word with the macro's body - `size_t far = 0` becomes `size_t = 0`.  The identifiers are renamed
(1.3.14 / 1.4); this check is the guard so the collision cannot come back.

    python tools/check_win_macros.py [repo]      # exit 1 and the file:line of each offender

The set is the source the Windows build compiles (.github/workflows/windows.yml: the top project's saguaro-qfn -
engines/qfn by add_subdirectory since the one-CMake step, no test programs - and maya / maya-ds4 / maya-mm3, plus
vision-qfn from engines/qfn/tools/vision; 1.4's runtime/ and models/ link into them): engines/qfn/src,
engines/qfn/include, engines/qfn/tools/vision, src, include, runtime and models (their tests/ folders with them:
cheap to keep clean, and a Windows build with tests on compiles them).  The test-only trees (tests/,
engines/qfn/tests/, bench/) are not in it: no Windows build compiles them.

Two rules, both reading code only - comments and string / character / raw-string literals are stripped first, so
prose may still say "far" or "small" (the preprocessor does not replace a macro name inside one):

1. A whole-word use of a macro word as an identifier is an offender (WORDS below): minwindef.h's far / near /
   pascal / cdecl (and FAR / NEAR / PASCAL / CDECL / CONST / VOID / IN / OUT / OPTIONAL), rpcndr.h's small / hyper,
   combaseapi.h's interface / PURE / THIS / THIS_, winnt.h's DELETE, wingdi.h / winuser.h / winbase.h's ERROR /
   OPAQUE / TRANSPARENT / ABSOLUTE / RELATIVE / DIFFERENCE / IGNORE (a windows.h without WIN32_LEAN_AND_MEAN brings
   them), the MSVC math.h's DOMAIN / SING / OVERFLOW / UNDERFLOW / TLOSS / PLOSS, and - win-far-small-14 N3's gap -
   winbase.h's A/W dispatch base names CreateEvent / DeleteFile / SendMessage (macros to the A or W form; the tree
   calls the explicit LoadLibraryA / CreateFileA, never a base name, so guarding them costs nothing).  A longer
   identifier that merely contains one (`small_read`, `far_pos`, `INFINITY`) is not: the preprocessor replaces whole
   tokens only.
   The SDK's own names the Windows code calls (INFINITE, MAX_PATH, WINAPI, TRUE, ...) are not in the list: using
   them is what they are for.

2. min / max: minwindef.h defines the function-like `min` / `max` macros unless NOMINMAX is set, and a qualified
   `std::min(a, b)` / `std::max(a, b)` written bare then expands into the macro's ternary and stops being a call
   to the standard library's function (the classic Windows break; engines/qfn's CMakeLists.txt sets NOMINMAX for
   every target on WIN32, and the tree's own files that include windows.h set it per file).  A file that includes
   <windows.h> and does not define NOMINMAX is an offender for every bare `std::min(` / `std::max(` it holds.
   The forms that survive the macros are not flagged: the parenthesised `(std::min)(a, b)` (the token before `(`
   is not `min`, so no expansion) and the explicit-template form `std::min<T>(a, b)` (the macro's `(` never
   follows the token `min`).  Bare unqualified `min(a, b)` / `max(a, b)` in the device code is the CUDA builtin's
   own name and is not this check's affair.

3. NOMINMAX for the whole build: each CMake project the Windows build configures (the top one for src / include,
   engines/qfn, engines/qfn/tools/vision) either sets it for every target on WIN32 (`add_compile_definitions(NOMINMAX)`
   in its CMakeLists.txt - the top project and engines/qfn do) or every file of it that includes <windows.h> defines
   NOMINMAX itself: a header after windows.h with a bare std::min would otherwise break, and the include order is
   not something a reader of one file can see.
   3b. A file's own `#define NOMINMAX` sits inside `#ifndef NOMINMAX` ... `#endif`: the projects pass -DNOMINMAX on
   WIN32, and an unguarded define meets it as a redefinition (C4005 / -Wmacro-redefined - an error under /WX).

N2 (win-far-small-14's review): rule 2's "windows.h is in reach" reads the two headers that pull windows.h in
themselves too - <winsock2.h> and <ole2.h> - and the offender is any QUALIFIED `::min(` / `::max(`, the
`std::numeric_limits<T>::max()` form included (the SDK's function-like max(a,b) macro expands the `max` token
wherever it is followed by `(`, qualified or not: `numeric_limits<int>::max()` broke the same way `std::max(`
does; `(std::max)(a,b)` and `std::max<T>(a,b)` still survive, as before).

N4 (the same review): the rules read code the Windows build compiles only.  Lines it never compiles are blanked
before the scan (line numbers kept): `#undef X` lines (the word after one is the macro's removal, not its use),
the dead branch of `#if 0`, the non-Windows branch of `#ifndef _WIN32` / `#if !defined(_WIN32)`, the Metal-only
branch of `#ifdef SAGUARO_GPU_METAL` / `#if defined(SAGUARO_GPU_METAL)` (the Windows build never defines that
one), and anything inside those - an `#else` / `#elif` at the depth such a block opened re-enables the rest (its
branch is the Windows build's).  Comments and literals are blanked first, so a `#if 0` inside one is no
directive.  The Metal tree (engines/qfn/metal/) is never in the scan set (ROOTS below; a test pins it), and the
`.mm` sources are not in EXTS: Mac-only files are not Windows code.

No compiler, no GPU, no card time: it reads the sources.  Exit code 0 clean, 1 an offender.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# the SDK's macro words as identifiers (rule 1): whole-word, case-sensitive - the macros themselves are
WORDS = ("far", "near", "pascal", "cdecl", "FAR", "NEAR", "PASCAL", "CDECL", "CONST", "VOID", "IN", "OUT", "OPTIONAL",
         "small", "hyper", "interface", "PURE", "THIS", "THIS_", "DELETE",
         "ERROR", "OPAQUE", "TRANSPARENT", "ABSOLUTE", "RELATIVE", "DIFFERENCE", "IGNORE",
         "DOMAIN", "SING", "OVERFLOW", "UNDERFLOW", "TLOSS", "PLOSS",
         # win-far-small-14 N3 / rc-owed-small NIT-3: the Win32 A/W dispatch base names (winbase.h macros to the
         # A or W form - CreateEvent to CreateEventA / CreateEventW).  The tree calls the explicit A forms
         # (LoadLibraryA, CreateFileA) and never a base name, and the whole-word regex does not match an A/W-
         # suffixed name, so guarding these costs nothing today and catches an identifier that collides with one.
         # What the tree DOES call - CloseHandle, GetLastError, the A/W forms - stays out, as the SDK's own do
         "CreateEvent", "DeleteFile", "SendMessage")

# the source sets the Windows build compiles (windows.yml: saguaro-qfn + maya / maya-ds4 / maya-mm3 + vision-qfn).
# N4: the Metal tree (engines/qfn/metal/) is never in it - the Mac build's own sources, no Windows build reads
# them (a test pins that) - and EXTS carries no `.mm`: the Mac-only files are not Windows code.
ROOTS = ("engines/qfn/src", "engines/qfn/include", "engines/qfn/tools/vision", "src", "include", "runtime", "models")
EXTS = {".h", ".hpp", ".cpp", ".cu", ".cuh", ".inc"}
# rule 3: the CMake project each source set belongs to (its CMakeLists.txt) - the most specific one wins
PROJECTS = (("engines/qfn/tools/vision/CMakeLists.txt", ("engines/qfn/tools/vision",)),
            ("engines/qfn/CMakeLists.txt", ("engines/qfn/src", "engines/qfn/include")),
            ("CMakeLists.txt", ("src", "include", "runtime", "models")))
GLOBAL_NOMINMAX_RE = re.compile(r"if\s*\(\s*WIN32\s*\)[^()]*?add_compile_definitions\s*\(\s*NOMINMAX\s*\)", re.S)
WINDOWS_H_RE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<windows\.h>", re.M | re.I)
# N2: the two headers that pull windows.h in themselves (winsock2.h for the socket types, ole2.h for the COM
# base - both include <windows.h> before any of their own declarations)
WINDOWS_PULLERS_RE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<(winsock2|ole2)\.h>", re.M | re.I)
NOMINMAX_DEF_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+NOMINMAX\b", re.M)
NOMINMAX_IFNDEF_RE = re.compile(r"^[ \t]*#[ \t]*ifndef[ \t]+NOMINMAX\b")

WORD_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, WORDS)) + r")(?![A-Za-z0-9_])")
# rule 2 (N2): a QUALIFIED `::min(` / `::max(` - the `(` right after the name, and no `(` before the qualifier
# (the parenthesised (std::min)(...) form); `std::min<T>(` never matches - the name is not followed by `(`.
# The qualifier is kept for the message: `std::max(` reads as before, `numeric_limits<int>::max()` as `::max(`.
# N2's scan is two-stage (a `((?:[A-Za-z_]\w*)?::)` qualifier group backtracks over every identifier run -
# seconds on generate.cpp): a literal `::` first, then the name; the qualifier and the (std::min)(...) guard
# are read off the match
COLON_COLON_RE = re.compile(r"::")
MINMAX_HEAD_RE = re.compile(r"(min|max)\s*\(")
RAW_STRING_RE = re.compile(r'R"([^\\ ()\t]*)\(')
NEXT_RE = re.compile(r'[/R"\']')
# N4: the lines the Windows build never compiles - `#undef X` (the macro's removal), the dead branch of `#if 0`,
# the non-Windows branch of `#ifndef _WIN32` / `#if !defined(_WIN32)`, the Metal-only branch of the
# SAGUARO_GPU_METAL guards (the Windows build never defines it) - and anything inside those
IF0_RE = re.compile(r"^[ \t]*#[ \t]*if[ \t]+0\b")
NOT_WIN32_RE = re.compile(r"^[ \t]*#[ \t]*ifndef[ \t]+_WIN32\b|"
                          r"^[ \t]*#[ \t]*if[ \t]+!defined[ \t]*\([ \t]*_WIN32[ \t]*\)[ \t]*$")
METAL_RE = re.compile(r"^[ \t]*#[ \t]*ifdef[ \t]+SAGUARO_GPU_METAL\b|"
                      r"^[ \t]*#[ \t]*if[ \t]+defined[ \t]*\([ \t]*SAGUARO_GPU_METAL[ \t]*\)[ \t]*$")
IF_RE = re.compile(r"^[ \t]*#[ \t]*if[a-z]*\b")   # (#if, #ifdef, #ifndef - the stack tracks every one)
ELSE_IF_RE = re.compile(r"^[ \t]*#[ \t]*el(?:se|if)\b")
ENDIF_RE = re.compile(r"^[ \t]*#[ \t]*endif\b")
UNDEF_RE = re.compile(r"^[ \t]*#[ \t]*undef\b")


def code_spans(text: str):
    """The code spans of a whole file: comments and string / character / raw-string literals removed."""
    spans = []
    i, n = 0, len(text)
    start = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            spans.append((start, i))
            j = text.find("\n", i)
            if j < 0:
                return spans, n
            i = j
            start = i
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            spans.append((start, i))
            j = text.find("*/", i + 2)
            if j < 0:
                return spans, n
            i = j + 2
            start = i
        elif c == "R" and i + 1 < n and text[i + 1] == '"':
            m = RAW_STRING_RE.match(text, i)
            if m:
                spans.append((start, i))
                j = text.find(")" + m.group(1) + '"', m.end())
                if j < 0:
                    return spans, n
                i = j + len(m.group(1)) + 2
                start = i
            else:
                i += 1
        elif c == '"' or c == "'":
            spans.append((start, i))
            q = c
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == q:
                    j += 1
                    break
                if text[j] == "\n" and q == "'":   # an unterminated char literal: the line ends it
                    j += 1
                    break
                j += 1
            i = j
            start = i
        else:
            m = NEXT_RE.search(text, i + 1)   # (straight to the next character that can open a comment or literal)
            i = m.start() if m else n
    spans.append((start, n))
    return spans, n


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


# the gap blanker's table: every ASCII character but the newline becomes a space (C-speed, per gap).  Non-ASCII
# stays: the walk below only ever reacts to an ASCII `#` at a line's start, and the word / min-max rules match
# ASCII only - a non-ASCII character inside a comment or a literal can be neither a directive nor a match.
_GAP_TABLE = str.maketrans({i: " " for i in range(128) if i != 10})


def blank_gaps(text: str, spans) -> str:
    """The text with everything outside `spans` (comments, string / character / raw-string literals) blanked to
    spaces, newlines kept - the same length and line structure, so a position maps to the file's own line."""
    out = []
    prev = 0
    for (s, e) in spans:
        out.append(text[prev:s].translate(_GAP_TABLE))
        out.append(text[s:e])
        prev = e
    out.append(text[prev:].translate(_GAP_TABLE))
    return "".join(out)


def blank_dead(text: str) -> str:
    """The text with the lines the Windows build never compiles blanked (N4): `#undef` lines, the dead branch of
    `#if 0`, the non-Windows branch of `#ifndef _WIN32` / `#if !defined(_WIN32)`, the Metal-only branch of
    `#ifdef SAGUARO_GPU_METAL` / `#if defined(SAGUARO_GPU_METAL)`, and anything inside those.  An `#else` /
    `#elif` at the depth such a block opened re-enables the rest (its branch is the live one for the Windows
    build); nested conditionals are tracked, so each `#endif` closes its own.  Comments and literals are already
    blanked by the caller, so a `#if 0` inside one is no directive.  A blanked line becomes spaces of its own
    length, so the result keeps the input's length and every position maps to the same line."""
    out = []
    stack = []                       # one entry per open #if-family line: is its current branch dead?
    for line in text.split("\n"):
        dead = any(stack)
        head = line.lstrip(" \t")
        if head[:1] != "#":          # (the common case: no directive on this line)
            out.append(" " * len(line) if dead else line)
            continue
        if UNDEF_RE.match(line):
            out.append(" " * len(line))
        elif IF_RE.match(line):
            stack.append(bool(IF0_RE.match(line) or NOT_WIN32_RE.match(line) or METAL_RE.match(line)))
            out.append(" " * len(line) if any(stack) else line)
        elif ELSE_IF_RE.match(line):
            if stack and stack[-1]:
                stack[-1] = False    # (the else / elif branch: the one a #if 0 / non-Windows / Metal guard does
                                     #  not take - live code for the Windows build; an unknown condition's branches
                                     #  stay scanned, as before - no false negatives)
            out.append(" " * len(line) if any(stack) else line)
        elif ENDIF_RE.match(line):
            if stack:
                stack.pop()
            out.append(" " * len(line) if any(stack) else line)
        else:
            out.append(" " * len(line) if dead else line)
    return "\n".join(out)


def qualified_minmax(code: str):
    """The (position, qualifier, name) of every qualified `::min(` / `::max(` in `code` (N2): the `(` right after
    the name (whitespace allowed), and no `(` before the qualifier - the parenthesised (std::min)(...) form's
    guard, as before.  The qualifier is the identifier run ending at the `::` (empty for `numeric_limits<int>::max(`,
    whose `::` follows a `>`).  Two-stage over one regex: a literal `::` first - the qualifier group of a single
    regex backtracks over every identifier run and costs seconds on generate.cpp."""
    out = []
    for m in COLON_COLON_RE.finditer(code):
        nm = MINMAX_HEAD_RE.match(code, m.end())
        if not nm:
            continue
        q = m.start()
        while q > 0 and (code[q - 1].isalnum() or code[q - 1] == "_"):
            q -= 1
        if q > 0 and code[q - 1] == "(":
            continue
        out.append((m.start(), code[q:m.start()], nm.group(1)))
    return out


def scan_file(path: Path, text: str, global_nominmax: bool = False):
    """The offenders of one source file: (line, what) list.  `global_nominmax`: its CMake project sets NOMINMAX for
    every target on WIN32 (rule 3).  Comments, literals and the lines the Windows build never compiles (N4) are
    blanked first - same length, so the offenders' line numbers are the file's own."""
    offenders = []
    spans, _ = code_spans(text)
    code = blank_dead(blank_gaps(text, spans))
    win = WINDOWS_H_RE.search(code)
    puller = None
    if win is None:
        puller = WINDOWS_PULLERS_RE.search(code)
        win = puller
    if win and not global_nominmax and not NOMINMAX_DEF_RE.search(code, 0, win.start()):
        if puller:
            offenders.append((line_of(text, win.start()),
                              f"<{puller.group(1)}.h> pulls <windows.h> in, and this file has no NOMINMAX: its "
                              f"CMake project does not set it for every target, so the file must define NOMINMAX "
                              f"before the include"))
        else:
            offenders.append((line_of(text, win.start()), "<windows.h> without NOMINMAX: its CMake project does not "
                                                          "set it for every target, so this file must define it "
                                                          "before the include"))
    lines = code.split("\n")
    for m in NOMINMAX_DEF_RE.finditer(code):              # rule 3b: the define guarded
        ln = line_of(code, m.start())
        prev = next((x for x in reversed(lines[:ln - 1]) if x.strip()), "")
        if not NOMINMAX_IFNDEF_RE.match(prev):
            offenders.append((ln, "`#define NOMINMAX` without `#ifndef NOMINMAX` around it: the build's -DNOMINMAX "
                                  "makes it a redefinition"))
    for m in WORD_RE.finditer(code):                      # rule 1: the code spans, dead lines blanked
        offenders.append((line_of(text, m.start()), f"`{m.group(1)}` as an identifier"))
    # rule 2 (N2) only where windows.h is in reach (itself or via winsock2.h / ole2.h) and NOMINMAX is not set
    if win and not global_nominmax and "NOMINMAX" not in code:
        for pos, qual, fn in qualified_minmax(code):
            offenders.append((line_of(text, pos),
                              f"bare `{qual}::{fn}(` with <windows.h> in reach and no NOMINMAX "
                              f"(numeric_limits<T>::max() included: the SDK's max(a,b) expands the token)"))
    offenders.sort()
    return offenders


def global_nominmax_of(root: Path) -> dict:
    """source-set root (relative) -> does its CMake project set NOMINMAX for every target on WIN32 (rule 3)."""
    out = {}
    for cml, sets in PROJECTS:
        try:
            text = (root / cml).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())   # (CMake comments out)
        for rel in sets:
            out[rel] = bool(GLOBAL_NOMINMAX_RE.search(code))
    return out


def scan(root: Path):
    """Every offender under `root`: (path, line, what) list, and the number of files scanned."""
    flags = global_nominmax_of(root)
    files = []
    for rel in ROOTS:
        d = root / rel
        if d.is_dir():
            files.extend(sorted(p for p in d.rglob("*") if p.suffix in EXTS and p.is_file()))
    found = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        own = max((r for r in flags if rel.startswith(r + "/")), key=len, default=None)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            found.append((p, 0, f"cannot read: {e}"))
            continue
        for line, what in scan_file(p, text, flags.get(own, False)):
            found.append((p, line, what))
    return found, len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", nargs="?", default=".", help="the repository root (default: cwd)")
    args = ap.parse_args()
    found, n_files = scan(Path(args.repo))
    for p, line, what in found:
        print(f"FAIL: {p}:{line}: {what}")
    bad = len(found)

    if bad:
        print(f"\n{bad} offender(s) in {n_files} file(s) scanned - the Windows build stops on them "
              f"(GitHub #31): rename the identifier (the macros replace whole tokens: a longer name is safe).")
        return 1
    print(f"clean: no Windows SDK macro word used as an identifier in the {n_files} file(s) of the "
          f"Windows-compiled source set ({', '.join(ROOTS)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())