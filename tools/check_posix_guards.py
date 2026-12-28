"""tools/check_posix_guards.py - the Windows build must compile: no file of the model trees may reach for a
POSIX-only header outside a guard the Windows build cannot take.

The Windows build (.github/workflows/windows.yml: clang-cl against the MSVC headers, MAYA_BUILD_TESTS=OFF)
compiles models/nemochonk, models/glimmer, runtime and app - the two model families saguaro-model builds for
the card-free Windows host (PLAN-rc2-windows-nc-gl, step 2) - and MSVC's CRT has no unistd.h, no sys/mman.h,
no pthread.h: an include the Windows build reaches stops it with C1083 (cannot open <unistd.h>).  rc2's F2 was
exactly that in models/nemochonk/model/nc_state.cpp (sys/mman.h, unistd.h and mmap / munmap / mincore / sysconf
without a _WIN32 arm); the port (VirtualAlloc reserve / commit / release, VirtualQuery's committed-byte answer
to mincore) and the sweep that followed it (nc_experts.cpp's CRT _open / _read / _lseeki64, host_main.cpp's
GlobalMemoryStatusEx, the test trees' guards) left every POSIX include of these trees behind a guard - this
check is the guard so the pattern cannot come back, the same role tools/check_win_macros.py plays for the SDK's
macro words.

    python tools/check_posix_guards.py [repo]      # exit 1 and the file:line of each offender

The set is the four trees this plan ports (their tests/ folders with them: a Windows build with tests on
compiles them, and the tree keeps them Windows-clean the same cheap way - check_win_macros.py's roots, narrowed
to what saguaro-model builds for these two models): models/nemochonk, models/glimmer, runtime, app.  The other
model families, engines/, src/, include/ are not in it: this is rc2-windows-nc-gl's own guard, and
check_win_macros.py holds the wider Windows-compiled set.

The headers are the ones MSVC's CRT does not have (POSIX_HEADERS, plus the linux/ and mach/ families):
unistd.h, sys/mman.h, sys/wait.h, pthread.h, dlfcn.h, sys/resource.h, sys/sysctl.h, sys/socket.h, sys/un.h,
sys/uio.h, sys/prctl.h, sys/eventfd.h, sys/epoll.h, sys/event.h, netinet/in.h, netinet/tcp.h, arpa/inet.h,
termios.h, spawn.h, poll.h, execinfo.h, ucontext.h, regex.h, malloc/malloc.h, linux/*, mach/*.  The ones MSVC
does have are not flagged - fcntl.h, sys/stat.h, sys/types.h, sys/time.h, signal.h, errno.h (the CRT provides
them) - nor the compiler's own (cpuid.h, intrin.h: not POSIX, and the tree's two cpuid.h includes sit behind
_MSC_VER anyway), nor the GPU's (cuda_runtime.h, hip/hip_runtime.h, nccl.h: the Windows build's own world).

A guard is any preprocessor condition the Windows build cannot take: the file is read as the Windows build
reads it - _WIN32 defined, every other macro undefined - and an include whose enclosing conditions all hold
there is an offender; one behind a condition that answers false (#ifndef _WIN32, #if !defined(_WIN32),
#if defined(__linux__), #if defined(__APPLE__), the #else of a #ifdef _WIN32, a nested guard of those) is not.
A POSIX header inside a Windows-only block (#ifdef _WIN32) is an offender too - that is the broken shape this
check exists for.  An expression this reader cannot take (a function call, an unknown operator) counts as
reached: no false negatives, the house rule (check_win_macros.py's N4).  Comments and string / character /
raw-string literals are blanked first, so prose may still say "#include <unistd.h>".

No compiler, no GPU, no card time: it reads the sources.  Exit code 0 clean, 1 an offender.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# the trees the Windows build compiles for these two models (PLAN-rc2-windows-nc-gl step 2), their tests/ with them
ROOTS = ("models/nemochonk", "models/glimmer", "models/ling", "runtime", "app")
EXTS = {".h", ".hpp", ".cpp", ".cu", ".cuh", ".inc"}

# the headers MSVC's CRT does not have (the docstring's list; linux/ and mach/ are families, the rest exact)
POSIX_HEADERS = {
    "unistd.h", "pthread.h", "dlfcn.h", "termios.h", "spawn.h", "poll.h",
    "execinfo.h", "ucontext.h", "regex.h",
    "sys/mman.h", "sys/wait.h", "sys/resource.h", "sys/sysctl.h",
    "sys/socket.h", "sys/un.h", "sys/uio.h", "sys/prctl.h",
    "sys/eventfd.h", "sys/epoll.h", "sys/event.h",
    "netinet/in.h", "netinet/tcp.h", "arpa/inet.h",
    "malloc/malloc.h",
}
POSIX_PREFIXES = ("linux/", "mach/")

INCLUDE_RE = re.compile(r"^[ \t]*#[ \t]*include(?:_next)?[ \t]*<([^<>\n]+)>")
IF_RE = re.compile(r"^[ \t]*#[ \t]*if\b[ \t]*(.*)$")
IFDEF_RE = re.compile(r"^[ \t]*#[ \t]*ifdef[ \t]*(.*)$")
IFNDEF_RE = re.compile(r"^[ \t]*#[ \t]*ifndef[ \t]*(.*)$")
ELIF_RE = re.compile(r"^[ \t]*#[ \t]*elif\b[ \t]*(.*)$")
ELSE_RE = re.compile(r"^[ \t]*#[ \t]*else[ \t]*$")
ENDIF_RE = re.compile(r"^[ \t]*#[ \t]*endif\b")
MACRO_RE = re.compile(r"^[A-Za-z_]\w*$")
RAW_STRING_RE = re.compile(r'R"([^\\ ()\t]*)\(')
# the condition's tokens: defined, an identifier, a number (0x included), the operators (the two-character
# ones first: a stray single & / | cannot be tokenized into one), the parentheses
COND_TOKEN_RE = re.compile(r"\s*(defined(?![A-Za-z0-9_])|[A-Za-z_]\w*|0[xX][0-9a-fA-F]+|[0-9]+|&&|\|\||[!&|()])")
# the character that can open a comment or a literal (the walk's jump target, as check_win_macros.py's NEXT_RE)
NEXT_RE = re.compile(r'[/R"\']')


class CondParseError(Exception):
    """A preprocessor condition this reader cannot take (a function call, an unknown operator): the block counts
    as Windows-reached - no false negatives, the house rule."""


def is_posix_header(name: str) -> bool:
    name = name.strip()
    if name in POSIX_HEADERS:
        return True
    return any(name.startswith(p) for p in POSIX_PREFIXES)


def strip_non_code(text: str) -> str:
    """The text with comments and string / character / raw-string literals blanked to spaces (newlines kept), the
    same length: a `#include` or `#if` written inside one is no directive, and every position maps to the file's
    own line.  The same walk check_win_macros.py's code_spans / blank_gaps do, in one pass."""
    out = list(text)
    n = len(text)

    def blank(s: int, e: int) -> None:
        for j in range(s, min(e, n)):
            if out[j] != "\n":
                out[j] = " "

    i = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            blank(i, n if j < 0 else j)
            i = n if j < 0 else j
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            blank(i, n if j < 0 else j + 2)
            i = n if j < 0 else j + 2
        elif c == "R" and i + 1 < n and text[i + 1] == '"':
            m = RAW_STRING_RE.match(text, i)
            if m:
                j = text.find(")" + m.group(1) + '"', m.end())
                j = n if j < 0 else j + len(m.group(1)) + 2
                blank(i, j)
                i = j
            else:
                i += 1
        elif c == '"' or c == "'":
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
            blank(i, j)
            i = j
        else:
            m = NEXT_RE.search(text, i + 1)   # (straight to the next character that can open one)
            i = m.start() if m else n
    return "".join(out)


def tokenize_cond(expr: str):
    """The condition's tokens; anything else (a comma, a `::`, a stray character) is a CondParseError."""
    ts = []
    i = 0
    while True:
        m = COND_TOKEN_RE.match(expr, i)
        if not m:
            rest = expr[i:].strip()
            if rest == "":
                return ts
            raise CondParseError(expr)
        i = m.end()
        ts.append(m.group(1))


class Parser:
    """The condition's value in a Windows build: _WIN32 defined, every other macro undefined (the Windows build's
    own world - the guards that answer false there are the ones a POSIX include may hide behind).  or / and / ! /
    the parentheses, `defined(X)` and `defined X`, an identifier (true only for _WIN32: every other macro is
    undefined there), a number."""

    def __init__(self, expr: str):
        self.ts = tokenize_cond(expr)
        self.i = 0

    def peek(self):
        return self.ts[self.i] if self.i < len(self.ts) else None

    def eat(self, tok: str) -> bool:
        if self.peek() == tok:
            self.i += 1
            return True
        return False

    def parse(self) -> bool:
        v = self.or_()
        if self.i != len(self.ts):
            raise CondParseError("trailing tokens")
        return v

    def or_(self) -> bool:
        v = self.and_()
        while self.eat("||"):
            v = v or self.and_()
        return v

    def and_(self) -> bool:
        v = self.unary()
        while self.eat("&&"):
            v = v and self.unary()
        return v

    def unary(self) -> bool:
        if self.eat("!"):
            return not self.unary()
        return self.primary()

    def primary(self) -> bool:
        tok = self.peek()
        if tok is None:
            raise CondParseError("unexpected end")
        if tok == "(":
            self.i += 1
            v = self.or_()
            if not self.eat(")"):
                raise CondParseError("unclosed (")
            return v
        if tok in (")", "|", "&", "&&", "||"):
            raise CondParseError(f"stray {tok}")
        self.i += 1
        if tok == "defined":
            nxt = self.peek()
            if nxt == "(":
                self.i += 1
                name = self.peek()
                if name is None or not MACRO_RE.match(name):
                    raise CondParseError("defined() of what")
                self.i += 1
                if not self.eat(")"):
                    raise CondParseError("unclosed defined(")
                return name == "_WIN32"
            if nxt is not None and MACRO_RE.match(nxt):
                self.i += 1
                return nxt == "_WIN32"
            raise CondParseError("defined of what")
        if MACRO_RE.match(tok):
            return tok == "_WIN32"   # (an identifier in a #if: the macro's value; undefined ones are 0 there)
        if re.match(r"^(0[xX][0-9a-fA-F]+|[0-9]+)$", tok):
            return int(tok, 0) != 0
        raise CondParseError(tok)


def eval_cond(expr: str) -> bool:
    """The condition's value in a Windows build, or a CondParseError (the caller counts that as reached)."""
    return Parser(expr).parse()


class Frame:
    """One open #if-family block: the current branch's taken-ness under the Windows build's world, and whether any
    branch so far took (#elif / #else after a taken branch are dead there)."""

    __slots__ = ("taken", "any_taken")

    def __init__(self, taken: bool):
        self.taken = taken
        self.any_taken = taken


def scan_file(text: str):
    """The offenders of one source file: (line, header) list.  Comments and literals are blanked first - same
    length, so the line numbers are the file's own."""
    code = strip_non_code(text)
    offenders = []
    stack = []
    for ln, line in enumerate(code.split("\n"), 1):
        reached = all(f.taken for f in stack)
        m = INCLUDE_RE.match(line)
        if m and reached and is_posix_header(m.group(1)):
            offenders.append((ln, m.group(1).strip()))
        m = IFDEF_RE.match(line) or IFNDEF_RE.match(line)
        if m:
            name = m.group(1).strip()
            if not MACRO_RE.match(name):
                stack.append(Frame(True))   # (not a macro name: no reader can take it - counted as reached)
                continue
            taken = name == "_WIN32"
            if IFNDEF_RE.match(line):
                taken = not taken
            stack.append(Frame(taken))
            continue
        m = IF_RE.match(line)
        if m:
            try:
                taken = eval_cond(m.group(1))
            except CondParseError:
                taken = True
            stack.append(Frame(taken))
            continue
        m = ELIF_RE.match(line)
        if m:
            if stack:
                f = stack[-1]
                if f.any_taken:
                    f.taken = False
                else:
                    try:
                        f.taken = eval_cond(m.group(1))
                    except CondParseError:
                        f.taken = True
                    f.any_taken = f.any_taken or f.taken
            continue
        if ELSE_RE.match(line):
            if stack:
                f = stack[-1]
                f.taken = not f.any_taken
                f.any_taken = True
            continue
        if ENDIF_RE.match(line):
            if stack:
                stack.pop()
            continue
    return offenders


def scan(root: Path):
    """Every offender under `root`: (path, line, header) list, and the number of files scanned."""
    files = []
    for rel in ROOTS:
        d = root / rel
        if d.is_dir():
            files.extend(sorted(p for p in d.rglob("*") if p.suffix in EXTS and p.is_file()))
    found = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            found.append((p, 0, f"<cannot read: {e}>"))
            continue
        for line, hdr in scan_file(text):
            found.append((p, line, hdr))
    return found, len(files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", nargs="?", default=".", help="the repository root (default: cwd)")
    args = ap.parse_args()
    found, n_files = scan(Path(args.repo))
    for p, line, hdr in found:
        print(f"FAIL: {p}:{line}: <{hdr}> is a POSIX-only header (MSVC has no {hdr}) and the Windows build "
              f"reaches it here: guard the include (#ifndef _WIN32 / #if !defined(_WIN32) / "
              f"#if defined(__linux__) / the #else of a #ifdef _WIN32) or give the file a Windows arm")
    bad = len(found)

    if bad:
        print(f"\n{bad} offender(s) in {n_files} file(s) scanned - the Windows build stops on them "
              f"(C1083: cannot open): guard the include or give the file a Windows arm.")
        return 1
    print(f"clean: no POSIX-only header outside a Windows guard in the {n_files} file(s) of "
          f"{', '.join(ROOTS)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())