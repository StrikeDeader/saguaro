"""tools/check_hip_compat.py - every CUDA runtime / cuBLAS name the AMD (HIP) build compiles must have a mapping in
include/saguaro/hip_compat/*.h.  The HIP build compiles the same CUDA-shaped sources with those headers forced in
(cmake/hip_backend.cmake), so a CUDA call added without its mapping breaks every AMD build - v1.0.21 did, with three
device queries from #44 (fixed in v1.0.22 by #52).  No ROCm or GPU is needed: it reads the sources.

    python tools/check_hip_compat.py [repo]      # exit 1 and the file:line of each unmapped name

Names inside CUDA-only code (#ifndef MAYA_USE_HIP, #if !defined(MAYA_USE_HIP), the #else of a MAYA_USE_HIP
block), comments and string literals are not counted.

The same reading refuses a pointer walked through a void* (G12, the card's batch 18: ROCm's clang says "error:
arithmetic on a pointer to void" where nvcc takes the GNU extension, so the CUDA build never sees it); hipDeviceptr_t
IS a void* there.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

NAME = re.compile(r"\b(cuda[A-Z]\w*|cublas[A-Z]\w*|CUBLAS_[A-Z0-9_]+|CUDA_R_\w+)\b")
SOURCES = ("*.cu", "*.cuh", "*.cpp", "*.hpp", "*.h")


def mapped_names(compat: Path) -> set:
    """What the compat headers define: #define NAME, and the inline functions/templates named like CUDA's."""
    out = set()
    for h in compat.glob("*.h"):
        text = h.read_text(encoding="utf-8", errors="replace")
        out |= set(re.findall(r"^\s*#\s*define\s+(\w+)", text, re.M))
        out |= {m for m in re.findall(r"\b(cuda\w+|cublas\w+)\s*\(", text) if f"{m}(" in text}
    return out


def strip_comments_and_strings(text: str) -> str:
    """The source with comments and string/char literals blanked (newlines kept, so line numbers stay)."""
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


def kind(cond: str) -> str:
    """'hip' when the condition holds only in the HIP build, 'cuda' when only in CUDA's, else 'other'."""
    c = cond.replace(" ", "")
    if "MAYA_USE_HIP" not in c or "||" in c:
        return "other"
    if "!defined(MAYA_USE_HIP)" in c or "!MAYA_USE_HIP" in c:
        return "cuda"
    return "hip"


def hip_lines(text: str):
    """(line number, code) for each line the HIP build compiles, as far as MAYA_USE_HIP decides."""
    stack = []          # per open #if: [kind of the condition, in its #else branch]
    for no, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
        if m:
            d, rest = m.group(1), m.group(2)
            if d == "ifdef":
                stack.append(["hip" if rest.strip() == "MAYA_USE_HIP" else "other", False])
            elif d == "ifndef":
                stack.append(["cuda" if rest.strip() == "MAYA_USE_HIP" else "other", False])
            elif d == "if":
                stack.append([kind(rest), False])
            elif d == "elif" and stack:
                stack[-1] = ["other", False]        # (an #elif chain: counted as compiled)
            elif d == "else" and stack:
                stack[-1][1] = True
            elif d == "endif" and stack:
                stack.pop()
            continue
        skipped = any((k == "cuda" and not in_else) or (k == "hip" and in_else) for k, in_else in stack)
        if not skipped:
            yield no, line


def in_fake_layer(repo: Path, f: Path) -> bool:
    """(src/gpu/fake and its tests are the CPU fake device backend's own layer: the compat headers define the
    cuda names themselves for the CPU build.  The HIP build never compiles them - the same reason sycl_compat is
    out of the scans - and a hip_compat mapping for their names would collide with the fake's own definitions.)"""
    return (repo / "src" / "gpu" / "fake") in f.parents or f.name.startswith("gpu_fake")


def unmapped(repo: Path) -> list:
    """[(file, line, name)] for every name the HIP build compiles without a mapping."""
    compat = repo / "include" / "saguaro" / "hip_compat"
    have = mapped_names(compat)
    found = []
    for top in ("src", "include", "tests"):
        for pat in SOURCES:
            for f in sorted((repo / top).rglob(pat)):
                # (include/saguaro/sycl_compat is the Intel build's own layer: the HIP build never compiles it)
                if compat in f.parents or compat.parent / "sycl_compat" in f.parents:
                    continue
                if in_fake_layer(repo, f):
                    continue
                text = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
                for no, line in hip_lines(text):
                    for name in NAME.findall(line):
                        if name not in have:
                            found.append((str(f.relative_to(repo)), no, name))
    return found


# NVIDIA's inline assembly: a PTX mnemonic with its type suffix, or a PTX register name.  AMD's own (v_, s_, ds_
# mnemonics, DPP controls) has no such dotted instruction and stays allowed.
PTX = re.compile(r"\b(mma\.sync|ldmatrix|cp\.async|mov\.[usb]\d|ld\.(global|shared|volatile)|st\.(global|shared)|"
                 r"prmt\.|lop3\.|shf\.|cvt\.|red\.|atom\.|fence\.|membar|bar\.sync|setp\.|selp\.|"
                 r"%%(globaltimer|clock|laneid|smid))")
ASM = re.compile(r"\b(asm|__asm__)\s*(volatile\s*|__volatile__\s*)?\(")
# CUDA headers the HIP build must find (the compat folder is on its include path, ROCm provides <mma.h>-free code)
HEADER = re.compile(r"#\s*include\s*<((cuda|cublas|cufft|curand|cusparse|nvtx|mma)[\w./]*)>")
# a pointer walked through a void* (G12, the card's batch 18): a cast to a void-ish type, then +/- before anything
# realigns it.  hipDeviceptr_t IS a void* on ROCm; the walk's own `->` / index and a cast that closes around the
# sum (ik2's (hipDeviceptr_t) (base + i * unit)) are not this.  += / -= walk the same way.
VOID_ARITH = re.compile(r"\((?:void\s*\*|hipDeviceptr_t)\)\s*[\w.]+(?:->[\w.]+)*(\[[^\]]*\])?\s*[-+](?!>)")


def raw_asm_text(lines: list, no: int) -> str:
    """the raw text of the asm statement starting on line `no` (1-based), up to its closing ');'"""
    out = []
    for k in range(no - 1, min(len(lines), no + 12)):
        out.append(lines[k])
        if ");" in lines[k]:
            break
    return "\n".join(out)


# what an AMD device pass defines (gfx1201: RDNA 4; gfx1100: RDNA 3 - both checked)
HIP_DEVICE = {"gfx1201": {"MAYA_USE_HIP": "1", "__HIPCC__": "1", "__HIP_DEVICE_COMPILE__": "1", "__HIP__": "1",
                          "__GFX12__": "1", "__gfx1201__": "1", "__AMDGCN__": "1"},
              "gfx1100": {"MAYA_USE_HIP": "1", "__HIPCC__": "1", "__HIP_DEVICE_COMPILE__": "1", "__HIP__": "1",
                          "__GFX11__": "1", "__gfx1100__": "1", "__AMDGCN__": "1"}}


def _eval_if(expr: str, macros: dict) -> bool:
    """a #if expression under `macros` (object-like defines; an unknown name is 0, as the preprocessor has it)"""
    e = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)",
               lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0", expr)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: macros.get(m.group(1), "0") if m.group(1) not in ("and", "or", "not")
               else m.group(1), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:  # noqa: BLE001 - an expression this does not read: counted as compiled
        return True


def device_lines(text: str, defs: dict):
    """(line number, code) for each line an AMD device pass compiles: #if / #ifdef / #elif evaluated, with the file's
    own object-like #defines and #undefs tracked (macros from included headers are not seen: 0)"""
    macros = dict(defs)
    stack = []   # [this branch taken, some branch of the chain taken, the enclosing taken]
    on = True
    for no, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)", s)
        if m:
            d, rest = m.group(1), m.group(2).strip()
            if d in ("ifdef", "ifndef", "if"):
                c = (rest.split()[0] in macros) if d == "ifdef" and rest else \
                    (rest.split()[0] not in macros) if d == "ifndef" and rest else _eval_if(rest, macros)
                stack.append([on and c, c, on])
                on = on and c
            elif d == "elif" and stack:
                t, any_, outer = stack[-1]
                c = not any_ and _eval_if(rest, macros)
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


def ptx_in_hip(repo: Path) -> list:
    """[(file, line)] for each inline PTX statement an AMD device pass compiles (clang cannot assemble PTX for AMD):
    the engines' sources (src/, not src/ik2 - no HIP target), each file's #if chain evaluated for gfx1201 and gfx1100"""
    found = set()
    for pat in SOURCES:
        for f in sorted((repo / "src").rglob(pat)):
            if "ik2" in f.relative_to(repo).parts[:2]:
                continue
            if in_fake_layer(repo, f):
                continue
            raw = f.read_text(encoding="utf-8", errors="replace")
            lines = raw.split("\n")
            text = strip_comments_and_strings(raw)
            for defs in HIP_DEVICE.values():
                for no, line in device_lines(text, defs):
                    if ASM.search(line) and PTX.search(raw_asm_text(lines, no)):
                        found.add((str(f.relative_to(repo)), no))
    return sorted(found)


def missing_headers(repo: Path) -> list:
    """[(file, line, header)] for each CUDA header an AMD device pass includes that include/saguaro/hip_compat/ lacks
    (the engines' sources, as ptx_in_hip)"""
    compat = repo / "include" / "saguaro" / "hip_compat"
    have = {h.name for h in compat.glob("*")}
    found = set()
    for top in ("src", "include"):
        for pat in SOURCES:
            for f in sorted((repo / top).rglob(pat)):
                if compat in f.parents or "ik2" in f.relative_to(repo).parts[:2]:
                    continue
                if in_fake_layer(repo, f):
                    continue
                raw = f.read_text(encoding="utf-8", errors="replace")
                for defs in HIP_DEVICE.values():
                    for no, line in device_lines(_strip_keep_includes(raw), defs):
                        m = HEADER.search(line)
                        if m and m.group(1) not in have:
                            found.add((str(f.relative_to(repo)), no, m.group(1)))
    return sorted(found)


def void_arith(repo: Path) -> list:
    """[(file, line)] for each pointer walked through a void* on a line the HIP build compiles - nvcc takes the
    GNU extension, ROCm's clang refuses it (batch 18 stopped the HIP build on five of them in src/hy4)"""
    found = set()
    for top in ("src", "include", "tests"):
        for pat in SOURCES:
            for f in sorted((repo / top).rglob(pat)):
                if in_fake_layer(repo, f):
                    continue
                text = strip_comments_and_strings(f.read_text(encoding="utf-8", errors="replace"))
                for no, line in hip_lines(text):
                    if VOID_ARITH.search(line):
                        found.add((str(f.relative_to(repo)), no))
    return sorted(found)


def _strip_keep_includes(text: str) -> str:
    """comments blanked, strings kept (an #include <...> line is all the header check reads)"""
    return re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), re.sub(r"//[^\n]*", "", text), flags=re.S)


# --- the dangling-declaration gate ---------------------------------------------------------------------------
# The scans above match CUDA / cuBLAS API names.  A C++ member or function a guard hides is not such a name:
# one declared only inside a CUDA-only region (#if !defined(MAYA_USE_HIP) ... #endif, not its #else) of a file,
# and used in a region the HIP build compiles of the same file, is a HIP build break no name-mapping scan sees
# (the 1.3.6 graphs port's graphs_armed / graphs_on / graphs_run / graphs_arm - mortar's gfx1201 rebuild).  This
# gate reads the declarations themselves.
#
# Method: walk each file's lines with a brace-frame stack (fn / rec / ctl).  Candidates: names the CUDA-only
# lines declare at record or file scope (no function body open), unqualified.  Suppression: names the
# HIP-compiled lines declare anywhere (members, locals, parameters, macros), unqualified - a qualified HIP
# declaration (void Model::graphs_arm) does not suppress, so a forwarder whose Impl member is CUDA-only still
# flags.  A header the HIP build compiles declares the name too (a struct's member, a function's parameter):
# that suppresses as well, but a header's function declaration does not - it is a different entity from a
# same-named CUDA-only member function.  A candidate whose name the HIP-compiled code mentions is a break.

STMT_KEYWORDS = {
    "return", "if", "else", "while", "for", "switch", "case", "default", "break", "continue", "goto",
    "throw", "co_return", "co_await", "co_yield", "delete", "try", "catch", "do", "assert", "static_assert",
}
# every other keyword: type keywords (int, char, const, static, ...) may end a type; the rest never declare
KEYWORDS = STMT_KEYWORDS | {
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch", "char", "char8_t", "char16_t",
    "char32_t", "class", "const", "constexpr", "consteval", "constinit", "continue", "decltype", "default",
    "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit", "export", "extern", "false", "float",
    "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not",
    "nullptr", "operator", "or", "private", "protected", "public", "register", "reinterpret_cast", "requires",
    "return", "short", "signed", "sizeof", "static", "static_cast", "struct", "switch", "template", "this",
    "thread_local", "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "concept", "final", "override", "import", "module",
}

NAME_OP = re.compile(r"(?:^|[^\w])([A-Za-z_]\w*)\s*(\(|=|;|\[)")
TYPEISH_CHARS = re.compile(r"[A-Za-z_][\w:<>*&\s]*\Z")
QUALIFIED = re.compile(r"::")
TYPE_DECL = re.compile(r"\b(?:struct|class|union|enum)\s+(\w+)")
MACRO_DECL = re.compile(r"#\s*define\s+(\w+)")
USING_DECL = re.compile(r"\busing\s+(\w+)\s*=")
TYPEDEF_DECL = re.compile(r"\btypedef\b[^;]*\b(\w+)\s*;")
VAR_LIST = re.compile(r"^[^();{}]*;[^();{}]*$")          # a variable-declaration line: no parens/braces
VAR_DECL = re.compile(r"\b([A-Za-z_]\w*)\s*(?:=[^,;]*)?\s*[,;]")
REC_OPEN = re.compile(r"\b(?:namespace|struct|class|union|enum)\b")
CTL_OPEN = re.compile(r"(?:if|for|while|switch|catch|else|do|try)\b")
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)


def _type_ok(before: str) -> bool:
    """the text before a matched name is type-shaped (not an expression, not a statement keyword)"""
    b = before.strip()
    if not b or not TYPEISH_CHARS.fullmatch(b):
        return False
    ids = re.findall(r"[A-Za-z_]\w*", b)
    return bool(ids) and ids[-1] not in STMT_KEYWORDS


def _frame_kind(text_before: str) -> str:
    """what a '{' preceded by text_before opens: a record (namespace / struct / class / union / enum),
    a function body (a signature's closing paren, a trailing return type allowed), or a control block"""
    t = text_before.strip()
    if REC_OPEN.search(t):
        return "rec"
    if CTL_OPEN.match(t):
        return "ctl"
    t = re.sub(r"->.*$", "", t)
    t = re.sub(r"\s*(?:const|noexcept|override|final)\s*$", "", t)
    return "fn" if t.endswith(")") else "ctl"


def _params(s: str, open_paren: int):
    """the parameter names of the call's paren list starting at open_paren (suppression side only)"""
    depth, i, n = 0, open_paren, len(s)
    start = None
    while i < n:
        c = s[i]
        if c == "(":
            depth += 1
            if depth == 1:
                start = i + 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if start is None:
        return
    for m in re.finditer(r"\b([A-Za-z_]\w*)\b", s[start:i]):
        name = m.group(1)
        if name in KEYWORDS:
            continue
        if s[m.end(): m.end() + 1] == "(":
            continue                      # a call inside a default argument, not a parameter
        yield name


def decl_names(line: str, params: bool = False, funcs: bool = True):
    """[(name, qualified)] for every declaration-shaped name one line declares"""
    out = []
    s = line.strip()
    if s.startswith("#"):
        m = MACRO_DECL.match(s)
        if m:
            out.append((m.group(1), False))
        return out
    for m in TYPE_DECL.finditer(s):
        out.append((m.group(1), False))
    for m in USING_DECL.finditer(s):
        out.append((m.group(1), False))
    for m in TYPEDEF_DECL.finditer(s):
        out.append((m.group(1), False))
    if VAR_LIST.match(s):
        for m in VAR_DECL.finditer(s):
            name = m.group(1)
            if name not in KEYWORDS:
                out.append((name, False))
        return out
    for m in NAME_OP.finditer(s):
        name, op = m.group(1), m.group(2)
        if name in KEYWORDS:
            continue
        before = s[: m.start(1)]
        if not _type_ok(before):
            continue
        qualified = bool(QUALIFIED.search(before))
        if op == "(":
            if funcs:
                out.append((name, qualified))
                if params:
                    for p in _params(s, m.end() - 1):
                        out.append((p, False))
        elif not qualified:
            out.append((name, False))      # `name =` / `name;` / `name[` with a type before: a declaration
    return out


def _includes(path: Path):
    """[(quote, name)] of a file's #includes, from its raw text (the stripper blanks the string the
    filename lives in)"""
    try:
        return INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def _resolve(repo: Path, quote: str, inc: str, from_dir: Path):
    """the repo file an #include names, or None (a system header, or one this tree does not carry).
    Quoted: the includer's directory first, then the tree's include roots (the house writes
    #include "saguaro/kernels/exl3.hpp" from src/kernels/cuda/ - root-relative, quoted)."""
    p = Path(inc)
    if p.is_absolute():
        return None
    cands = ([from_dir / p] if quote == '"' else []) + [repo / root / p for root in
                                                        ("include", "src", "engines/qfn/include",
                                                         "third_party/ggml", "third_party/llama.cpp/ggml/include")]
    for c in cands:
        if c.is_file():
            return c
    return None


def _header_decls(repo: Path, path: Path, cache: dict, seen: set) -> set:
    """the unqualified names a header declares in regions the HIP build compiles - and, transitively,
    the ones its own includes' headers do (a struct a .cu's CUDA-only code shadows by member name is
    declared in a header the HIP build compiles too: its members suppress the .cu's candidates)"""
    if path in cache:
        return cache[path]
    if path in seen:
        return set()
    seen.add(path)
    out = set()
    try:
        text = strip_comments_and_strings(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        cache[path] = out
        return out
    lines = list(enumerate(text.split("\n"), 1))
    hip = {no for no, _ in hip_lines(text)}
    for no, line in lines:
        if no in hip:
            # (funcs=False: a header's function declaration is a different entity from a same-named
            #  CUDA-only member function - Model::graphs_arm in the header vs Impl::graphs_arm in the
            #  CUDA-only block - so it must not suppress the member's candidate; variables, types and
            #  macros are the same name for the same thing wherever they are declared)
            for name, qualified in decl_names(line, funcs=False):
                if not qualified:
                    out.add(name)
    for quote, inc in _includes(path):
        dep = _resolve(repo, quote, inc, path.parent)
        if dep is not None:
            out |= _header_decls(repo, dep, cache, seen)
    cache[path] = out
    return out


def _dangling_file(repo: Path, path: Path, hcache: dict):
    """[(line, name)] for each name path's HIP build compiles that its own CUDA-only regions declare alone"""
    text = strip_comments_and_strings(path.read_text(encoding="utf-8", errors="replace"))
    lines = list(enumerate(text.split("\n"), 1))
    hip = {no for no, _ in hip_lines(text)}
    h_decl = set()
    for quote, inc in _includes(path):
        dep = _resolve(repo, quote, inc, path.parent)
        if dep is not None:
            h_decl |= _header_decls(repo, dep, hcache, set())
    stack = []                              # open brace frames: "fn" / "rec" / "ctl"
    prev = ""                               # the last non-directive, non-blank line (a '{' alone on its
                                            #  line takes its frame kind from the signature above it)
    h_code = []
    h_macro = set()
    d_cand = []                             # [(line, name)] CUDA-only, record/file scope, unqualified
    for no, line in lines:
        s = line.strip()
        in_fn = "fn" in stack
        if no in hip:
            h_code.append(line)
            for name, qualified in decl_names(line, params=True):
                if not qualified:
                    h_decl.add(name)
            m = MACRO_DECL.match(s)
            if m:
                h_macro.add(m.group(1))
        elif not in_fn:
            for name, qualified in decl_names(line):
                if not qualified:
                    d_cand.append((no, name))
        # brace frames: declarations were read against the frames open before this line's braces
        if not s.startswith("#"):
            i, last = 0, 0
            while i < len(line):
                c = line[i]
                if c == "{":
                    ctx = line[last:i]
                    if not ctx.strip():
                        ctx = prev
                    stack.append(_frame_kind(ctx))
                    last = i + 1
                elif c == "}":
                    if stack:
                        stack.pop()
                    last = i + 1
                i += 1
            if s and not s.startswith("#"):
                prev = line
    h_text = "\n".join(h_code)
    found, seen = [], set()
    for no, name in d_cand:
        if name in seen or name in h_decl or name in h_macro:
            continue
        if re.search(r"\b" + re.escape(name) + r"\b", h_text):
            found.append((no, name))
            seen.add(name)
    return found


def dangling_decls(repo: Path) -> list:
    """[(file, line, name)] for each name a file's HIP build compiles that its own CUDA-only regions declare
    alone - a member / function a guard hides from the AMD build (the graphs port's class of break)"""
    compat = repo / "include" / "saguaro" / "hip_compat"
    found = []
    hcache = {}
    for top in ("src", "include", "tests"):
        for pat in SOURCES:
            for f in sorted((repo / top).rglob(pat)):
                # (the compat headers are the HIP layer itself, and sycl_compat is the Intel build's: neither
                #  is a CUDA-shaped source the AMD build compiles through a guard)
                if compat in f.parents or compat.parent / "sycl_compat" in f.parents:
                    continue
                if in_fake_layer(repo, f):
                    continue
                for no, name in _dangling_file(repo, f, hcache):
                    found.append((str(f.relative_to(repo)), no, name))
    return found


def main() -> int:
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    bad = unmapped(repo)
    for f, no, name in bad:
        print(f"{f}:{no}: {name} has no mapping in include/saguaro/hip_compat/ (the AMD build will not compile)")
    ptx = ptx_in_hip(repo)
    for f, no in ptx:
        print(f"{f}:{no}: inline PTX the HIP build compiles - guard it with #if !defined(MAYA_USE_HIP)")
    hdr = missing_headers(repo)
    for f, no, h in hdr:
        print(f"{f}:{no}: <{h}> is not in include/saguaro/hip_compat/ (the AMD build will not find it)")
    ar = void_arith(repo)
    for f, no in ar:
        print(f"{f}:{no}: arithmetic on a void* (hipDeviceptr_t is one) - ROCm's clang refuses it; walk the bytes "
              f"as a (char*) / (uint8_t*) and cast the sum")
    dang = dangling_decls(repo)
    for f, no, name in dang:
        print(f"{f}:{no}: '{name}' is declared only in CUDA-only code and the HIP build compiles its use - "
              f"guard the use with #if !defined(MAYA_USE_HIP), or give the HIP build an inert declaration")
    if not bad and not ptx and not hdr and not ar and not dang:
        print("hip_compat: every CUDA name and header the HIP build compiles has a mapping, no inline PTX, "
              "no void* arithmetic, and no CUDA-only declaration the HIP build uses")
    return 1 if bad or ptx or hdr or ar or dang else 0


if __name__ == "__main__":
    sys.exit(main())
