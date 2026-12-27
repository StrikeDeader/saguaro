#!/usr/bin/env python3
"""tools/hip_syntax_check.py - every source of the AMD (HIP) build through ROCm's clang with -fsyntax-only
(host and device passes, no GPU, no link), with the flags of a real CMake configure - so a HIP build break shows
on a PC without an AMD GPU too, if it has ROCm's compiler and headers.

beta.11's break is the reason for the redesign: engines/qfn's strata_exec (a plain .cpp library) reached
<cuda_runtime.h> without linking the GPU runtime target, so its compile had no ROCm include path, and the
stock AMD build stopped at stage_serve.cpp.  The check that should have seen it passed, because it mirrored
CMake's flags by hand and added the ROCm include path to every file itself - hiding exactly that class of
defect.  This check therefore derives every compile from a real CMake configure of the build's own CMakeLists
(MAYA_ENABLE_HIP + SAGUARO_QFN, the setup's own HIP configure line, engines/qfn inside the one tree):
compile_commands.json says what CMake gives each target, and the check runs -fsyntax-only per entry with
exactly those flags - nothing added, nothing mirrored.  A library that forgets the GPU runtime target loses
the runtime target's interface (the ROCm include path among it) in its recorded compile, and its files fail
here the way they failed on the card host.

Before the configure, a static scan reads engines/qfn/CMakeLists.txt and the headers: every engine library the
HIP build configures whose sources transitively include <cuda_runtime.h> must link the GPU runtime target (or
a target whose interface carries it - strata_mmq's HIP branch links hip::host directly); beta.11's strata_exec
is that defect, and the scan names it without a compiler.

The configure needs more than the syntax toolchain (compiler + headers) gives: ROCm's CMake package configs
(hip, hipblas, hipblaslt, rocblas, and hip-lang for CMake's HIP detection), and - on a toolchain with no
device libraries and no lld / clang-offload-bundler - the device pipeline the compiler test drives.  Where
--rocm is a full ROCm install all of it is found there and used as is; where it is the syntax toolchain the
check synthesizes the stand-ins under its build folder (scratch/hip-syntax by default) and says what it did.
Without --rocm's clang and HIP headers the check fails loudly - it never adds include paths of its own.

    python tools/hip_syntax_check.py --rocm /opt/rocm [--ggml third_party/llama.cpp] [--arch gfx1201]
                                     [-j 8] [--build-dir scratch/hip-syntax]

--rocm: a ROCm install, or the syntax toolchain (llvm/bin/clang-20 + the clang / clang++ links and *.cfg,
llvm/lib/clang/20/include, include/ and share/hip/version); SAGUARO_HIP_SYNTAX_ROCM names it for
tools/test_hip_compat.py, which skips the check when it is not set.  --ggml: the llama.cpp at setup.py's pin
(the build's ggml comes from it, and the MMQ sources compile against its ggml-cuda).  --build-dir: where the
configure, its stand-ins and the compilers' temp files go (all under the repo; wiped and re-configured each
run - a stale CMake cache is the #575 hazard engines/qfn's own hip_backend.cmake documents).  The file list is
the database's: every entry the configure writes, per tree, counts printed together.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QFN_REL = "engines/qfn"

# ---- the static scan: a GPU-build library that reaches <cuda_runtime.h> but does not link the GPU runtime ----
# The backend assignment the check's configure runs under (the top level's SAGUARO_QFN + MAYA_ENABLE_HIP branch:
# engines/qfn's CMakeLists.txt sets these itself there).  A guard condition the evaluator cannot decide is
# neither confirmed nor refused - the target stays in scope, so an undecided guard can only over-scan.
HIP_CONFIG = {"SAGUARO_ENABLE_HIP": True, "SAGUARO_ENABLE_CUDA": False, "SAGUARO_PREFILL_MMQ": True,
              "SAGUARO_NATIVE_EXPERTS": True, "SAGUARO_HIP_GFX906": False,
              # the check's configure does not build the model-host library (saguaro_qfn_host, whose
              # runtime link is indirect through ${_qfn_program_libs}): decide its guard false here, as
              # configure_args sets it, so the scan does not over-scan a target this configure never builds
              "SAGUARO_QFN_HOST": False}
# The GPU runtime's spellings on a link line: the variable the tree uses, the interface target it names on the
# wave32 HIP branch, and hip::host - strata_mmq's HIP branch links it directly (the ggml MMQ library's shape:
# no strata_hip_runtime interface, the ROCm include path from hip::host itself).
RUNTIME_TOKENS = {"${_strata_gpu_runtime_target}", "strata_hip_runtime", "hip::host"}
SRC_EXT = (".cpp", ".cu", ".c", ".cc")
MARK = "cuda_runtime.h"          # the include that needs the runtime target's interface on every backend
NON_TARGET_KIND = {"INTERFACE", "ALIAS", "IMPORTED"}
# The include roots the engine's sources resolve against (the recorded compiles' -I set, plus the engine's own
# source tree for the quoted "src/..." includes).
SCAN_ROOTS = ("include", "src", "runtime/mem/include", "runtime/platform/include", "runtime/sample/include",
              "include/saguaro/hip_compat")

_INC = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[>"]', re.M)


def _strip(line: str) -> str:
    """A CMakeLists line without its comment (a # outside a quote starts one; the quote walk keeps a message
    string's # - CMakeLists.txt:507's "#220" - harmless)."""
    out, quote = [], None
    for c in line:
        if quote:
            out.append(c)
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            out.append(c)
        elif c == "#":
            break
        else:
            out.append(c)
    return "".join(out)


def _closed(text: str) -> bool:
    """Whether a condition's text (everything after the if's opening paren) carries its closing paren."""
    s = text.rstrip()
    return s.endswith(")") and s.count(")") - s.count("(") >= 1


def _cond_closes(text: str) -> bool:
    return _closed(text)


def _guard_chains(lines: list) -> dict:
    """{line: [branch condition per open if]} - the if group's branch chain a target on that line sits in.
    An elseif's own condition replaces its group's entry (a target in that branch is configured by the
    branch's condition alone - the if's own condition being false is what reaches the branch); an else()
    marks its group ELSE (undecidable here: the target stays in scope unless an outer branch is decided
    false).  A condition spanning lines is read to its close."""
    chains, stack = {}, []
    buf = None                                    # (kind, text) while an if condition spans lines

    def record(n):
        chains[n] = [g[0] for g in stack]

    for n, raw in enumerate(lines, 1):
        line = _strip(raw).strip()
        if buf is not None:
            buf = (buf[0], buf[1] + " " + line)
            if not _cond_closes(buf[1]):
                continue
            kind, text = buf
            buf = None
        else:
            m = re.match(r"(if|elseif)\s*\((.*)$", line)
            if m:
                kind, text = m.group(1), m.group(2)
                if not _cond_closes(text):
                    buf = (kind, text)
                    continue
            elif re.match(r"else\s*\(", line) and stack:
                stack[-1] = ["ELSE"]
                record(n)
                continue
            elif re.match(r"endif\s*\(", line) and stack:
                stack.pop()
                record(n)
                continue
            else:
                record(n)
                continue
        text = text.rstrip()
        text = text[:-1] if text.endswith(")") else text
        if kind == "if":
            stack.append([text.strip()])
        elif stack:
            stack[-1] = [text.strip()]
        record(n)
    return chains


def _eval(cond: str, known: dict):
    """True / False / None (undecided) for a CMake if condition over the backend assignment.  AND / OR / NOT
    and bare variables are decided; every other form (STREQUAL, MATCHES, DEFINED, TARGET, EXISTS, an unknown
    variable) is None - the scan then keeps the target in scope rather than guess."""
    cond = cond.strip()
    if not cond:
        return None
    if cond.startswith("(") and _closed(cond + ")"):
        return _eval(cond[1:-1], known)

    def split_top(text: str, word: str):
        parts, depth, cur, i, up = [], 0, [], 0, text.upper()

        def wordish(j: int) -> bool:
            # (hip-full-build-check #1: `_` is part of an identifier - the old isalnum() boundary split
            #  a variable named e.g. X_OR_Y at the OR, reading it as two unknown fragments)
            return j < len(text) and (text[j].isalnum() or text[j] == "_")

        while i < len(text):
            c = text[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            if depth == 0 and up.startswith(word, i) and (i == 0 or not wordish(i - 1)) \
                    and (i + len(word) >= len(text) or not wordish(i + len(word))):
                parts.append("".join(cur))
                cur = []
                i += len(word)
                continue
            cur.append(c)
            i += 1
        parts.append("".join(cur))
        return parts

    vals = []
    for or_part in split_top(cond, "OR"):
        av = []
        for a in split_top(or_part, "AND"):
            a = a.strip()
            if a.upper().startswith("NOT "):
                v = _eval(a[4:], known)
                av.append(None if v is None else not v)
            elif a.startswith("(") and a.endswith(")"):
                av.append(_eval(a[1:-1], known))
            elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", a):
                av.append(known.get(a))
            else:
                av.append(None)
        if any(v is False for v in av):
            vals.append(False)
        elif all(v is True for v in av):
            vals.append(True)
        else:
            vals.append(None)
    if any(v is True for v in vals):
        return True
    if all(v is False for v in vals):
        return False
    return None


def _guarded_out(chain: list, known: dict) -> bool:
    """Whether the target sits in a guard the HIP configure refuses: a branch condition decided false.  An
    ELSE entry is undecided (the group's earlier branches are not in the chain) and never excludes."""
    return any(_eval(e, known) is False for e in chain if e and e != "ELSE")


def _located(text: str, name: str):
    """(line, args) for every name(...) in the comment-stripped text, balanced over parens."""
    out, i, pat = [], 0, name + "("
    while True:
        j = text.find(pat, i)
        if j < 0:
            return out
        k, depth = j + len(pat), 1
        while k < len(text) and depth:
            depth += (text[k] == "(") - (text[k] == ")")
            k += 1
        out.append((text.count("\n", 0, j) + 1, text[j + len(pat):k - 1]))
        i = k


def scan_missing_gpu_runtime_links(repo: Path) -> list:
    """[(library, source)] of the engine's HIP-build libraries whose sources transitively include
    <cuda_runtime.h> but whose own compile carries no GPU runtime target's interface.  The beta.11 class:
    strata_exec reached cuda_runtime.h through verify.hpp without linking strata_hip_runtime, so its compile
    had no ROCm include path and hip/hip_runtime.h was not found on the card host.  Libraries only (the plan's
    wording); a target defined twice under two backend branches carries the union of both definitions'
    sources, each guarded on its own definition line (hip-full-build-check #2: the overwrite used to leave
    the first definition's sources unscanned - strata_mmq's shape); its link lines merge, a superset, so the
    scan can only under-flag there, the compile sweep being the authority."""
    cmk_path = repo / QFN_REL / "CMakeLists.txt"
    text = "\n".join(_strip(ln) for ln in cmk_path.read_text(encoding="utf-8").splitlines())
    chains = _guard_chains(text.splitlines())

    libs = {}        # name -> (kind, [(line, source)])
    for start, args in _located(text, "add_library"):
        toks = [t for t in args.replace("\n", " ").split() if t and not t.startswith("#")]
        if not toks or toks[0].startswith("$"):
            continue
        kind = next((x for x in toks[1:] if x in ("STATIC", "SHARED", "MODULE", "OBJECT", "INTERFACE", "ALIAS",
                                                  "IMPORTED")), "")
        srcs = [(start, t) for t in toks[1:] if t.endswith(SRC_EXT)]
        # (hip-full-build-check #2: the second definition used to overwrite the first's sources - strata_mmq's
        #  CUDA branch lists real sources, its HIP branch a variable, and the variable-only entry left the
        #  target unscanned; the entry now carries the union, each source with the line it was defined on)
        kind0, prev_srcs = libs.get(toks[0], ("", []))
        libs[toks[0]] = (kind or kind0, prev_srcs + srcs)

    links = {}       # target -> [(scope, dep)]
    for _start, args in _located(text, "target_link_libraries"):
        toks = [t for t in args.replace("\n", " ").split() if t and not t.startswith("#")]
        if not toks:
            continue
        scope = None
        for dep in toks[1:]:
            if dep in ("PUBLIC", "INTERFACE", "PRIVATE"):
                scope = dep
            else:
                links.setdefault(toks[0], []).append((scope or "PRIVATE", dep))

    roots = [repo / d for d in SCAN_ROOTS] + [repo / QFN_REL / "include", repo / QFN_REL / "src",
                                              repo / QFN_REL / "third_party" / "ggml"]

    def _resolve(inc: str, from_file: Path):
        for base in (from_file.parent, *roots):
            q = base / inc
            if q.is_file():
                return q.resolve()
        return None

    def _reaches(src: Path, seen: set) -> bool:
        if src in seen or not src.is_file():
            return False
        seen.add(src)
        try:
            body = src.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        for inc in _INC.findall(body):
            if inc == MARK or inc.endswith("/" + MARK):
                return True
            nxt = _resolve(inc, src)
            if nxt is not None and _reaches(nxt, seen):
                return True
        return False

    def _interface_has(dep: str, depth: int) -> bool:
        """dep's INTERFACE (what its own compilation and its dependents see) carries a runtime token."""
        if depth > 8:
            return False
        for scope, d in links.get(dep, []):
            if scope not in ("PUBLIC", "INTERFACE"):
                continue
            if d in RUNTIME_TOKENS:
                return True
            if d in libs and _interface_has(d, depth + 1):
                return True
        return False

    def _own_has(tgt: str, depth: int) -> bool:
        """tgt's own compile carries a runtime token's interface: a direct link (any scope) or a linked
        target's PUBLIC / INTERFACE chain to one (a PRIVATE link of the dependency does not travel)."""
        if depth > 8:
            return False
        for scope, d in links.get(tgt, []):
            if d in RUNTIME_TOKENS:
                return True
            if d in libs and _interface_has(d, depth + 1):
                return True
        return False

    bad = []
    for name, (kind, srcs) in sorted(libs.items()):
        if kind in NON_TARGET_KIND or not srcs:
            continue
        # (the guard exclusion reads each source's OWN definition line: with a target defined twice, one
        #  branch's guard must not silence the other's sources - hip-full-build-check #2)
        for _start, rel in srcs:
            if _guarded_out(chains.get(_start, []), HIP_CONFIG):
                continue                  # (a definition in a branch the HIP configure refuses)
            if _reaches((repo / QFN_REL / rel).resolve(), set()):
                if not _own_has(name, 0):
                    bad.append((name, rel))
                break
    return bad


# ---- the check's CMake configure ------------------------------------------------------------------------
# The adaptations a syntax toolchain needs and a full ROCm install does not, each one a configure entry the
# database records and the sweep then runs exactly:
#   -nogpulib            the toolchain carries no device libraries (a full ROCm has them; the flag is a no-op
#                        for -fsyntax-only either way)
#   -x hip               CMake's HIP rule hands clang the .cu without a language marker when its HIP compiler
#                        identification came out unknown (this toolchain's), and clang then reads .cu as CUDA;
#                        the marker is the HIP language CMake meant
#   -std=c++20           the tree's CMAKE_CXX_STANDARD 20; CMake 3.31's HIP language does not carry a CXX
#                        standard into HIP compiles, and the kernels are C++20 (std::popcount, std::bit_cast)
#   the two platform defines on CMAKE_CXX_FLAGS   the .cpp compiles of a GPU-gated library reach
#                        <cuda_runtime.h> -> the hip_compat shim -> <hip/hip_runtime.h> in plain C++ mode,
#                        where ROCm's hip_common.h auto-enables __HIP_PLATFORM_AMD__ only for clang in HIP
#                        mode ("Other compiler (GCC,ICC,etc) need to set one of these macros explicitly")
#   STATIC_LIBRARY       the compiler test's link step needs clang's builtins runtime library, which the
#                        toolchain does not carry; the test's compile is what validates the compiler
HIP_FLAGS = "-nogpulib -x hip -std=c++20"
CXX_FLAGS = "-D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1"

_LLD_SHIM = """#!/bin/sh
# Stand-in lld, written by tools/hip_syntax_check.py for a --rocm that is the syntax toolchain (no device
# libraries, no lld): CMake's HIP compiler test compiles a test source, and clang's device pipeline at -c
# time runs amdgcn-link.  This writes the -o target so the embed step finds a file.  Nothing the check builds
# ever links or runs - every compile the check runs is -fsyntax-only, which never reaches amdgcn-link - and
# on a full ROCm install the real lld is first on PATH and this is never used.
out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  prev="$a"
done
[ -n "$out" ] && : > "$out"
exit 0
"""

_BUNDLER_SHIM = """#!/bin/sh
# Stand-in clang-offload-bundler, written by tools/hip_syntax_check.py beside the stand-in lld: the syntax
# toolchain carries neither, and clang's device-object bundling at -c time cannot run without it.  This
# writes the -output target so the embed step finds a file.  Nothing the check builds ever links or runs, and
# on a full ROCm install the real bundler is first on PATH and this is never used.
out=""
prev=""
for a in "$@"; do
  case "$a" in
    -output=*) out="${a#-output=}" ;;
  esac
  if [ "$prev" = "-output" ]; then out="$a"; fi
  prev="$a"
done
[ -n "$out" ] && : > "$out"
exit 0
"""


def _pkg_config(pkg: str, target: str, version_var: str, rocm: Path) -> str:
    return (f"# Synthesized stand-in for ROCm's {pkg}-config.cmake, written by tools/hip_syntax_check.py for\n"
            f"# a --rocm that is the syntax toolchain (compiler + headers, no lib/cmake tree).  It gives the\n"
            f"# build the target ROCm's own package gives it, carrying the ROCm include directory; no link\n"
            f"# libraries ride it - the check runs -fsyntax-only and never links.  (The rocm root is baked in\n"
            f"# at generation time: CMake's try_compile test projects do not see the configure's -D entries.)\n"
            f'set(_hip_syntax_rocm_root "{rocm}")\n'
            f"if(NOT TARGET {target})\n"
            f"  add_library({target} INTERFACE IMPORTED)\n"
            f"  set_target_properties({target} PROPERTIES\n"
            f'    INTERFACE_INCLUDE_DIRECTORIES "${{_hip_syntax_rocm_root}}/include")\n'
            f"endif()\n"
            f'set({version_var} "7.1.0" CACHE STRING "" FORCE)\n')


def prepare(rocm: Path, work: Path) -> dict:
    """The toolchain the configure runs with: clang, the CMake prefix path, the detection root, the PATH and
    environment.  Fails loudly when --rocm has no clang or no HIP headers - the check never adds include paths
    of its own to hide that.  Synthesizes under `work` only what the toolchain lacks (a full ROCm install
    supplies all of it: nothing is written then)."""
    clang = rocm / "llvm" / "bin" / "clang++"
    if not clang.exists():
        raise FileNotFoundError(
            f"no ROCm clang at {clang}: --rocm names a ROCm install (its llvm/bin/clang++) or the syntax "
            f"toolchain (a copy of its llvm/bin/clang-20 + the clang / clang++ links and *.cfg, "
            f"llvm/lib/clang/20/include, include/ and share/hip/version)")
    if not (rocm / "include" / "hip" / "hip_runtime.h").is_file():
        raise FileNotFoundError(
            f"no ROCm HIP headers at {rocm / 'include' / 'hip' / 'hip_runtime.h'}: --rocm names a ROCm "
            f"install or the syntax toolchain; the check does not add include paths of its own")
    info = {"clang": clang, "prefix": [str(rocm)], "shim_bin": None}
    # CMake's HIP detection wants the hip-lang package under the ROCm root; the engine's HIP backend wants the
    # hip / hipblas (+ hipblaslt, rocblas) packages on the prefix path.  A full install has them; the syntax
    # toolchain has none, so they are synthesized (the rocm root baked in).
    detect = rocm
    if not any((rocm / d / "cmake" / "hip-lang" / "hip-lang-config.cmake").is_file()
               for d in ("lib", "lib64")):
        detect = work / "rocm-root"
        (detect / "lib" / "cmake" / "hip-lang").mkdir(parents=True, exist_ok=True)
        (detect / "lib" / "cmake" / "hip-lang" / "hip-lang-config.cmake").write_text(
            _pkg_config("hip-lang", "hip::host", "hip-lang_VERSION", rocm), encoding="utf-8")
    if not (rocm / "lib" / "cmake" / "hip" / "hip-config.cmake").is_file():
        prefix = work / "cmake-prefix"
        for pkg, tgt, var in (("hip", "hip::host", "hip_VERSION"), ("hipblas", "roc::hipblas", "hipblas_VERSION"),
                              ("hipblaslt", "roc::hipblaslt", "hipblaslt_VERSION"),
                              ("rocblas", "roc::rocblas", "rocblas_VERSION")):
            d = prefix / "lib" / "cmake" / pkg
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{pkg}-config.cmake").write_text(_pkg_config(pkg, tgt, var, rocm), encoding="utf-8")
        info["prefix"].append(str(prefix))
    # The device pipeline the compiler test drives: the real tools when the install has them, stand-ins when
    # it does not.  The stand-in folder goes last on PATH so a real lld / clang-offload-bundler always wins.
    path = [str(rocm / "llvm" / "bin")]
    if not ((rocm / "llvm" / "bin" / "lld").exists() or (rocm / "llvm" / "bin" / "clang-offload-bundler").exists()):
        shim = work / "bin"
        shim.mkdir(parents=True, exist_ok=True)
        for name, body in (("lld", _LLD_SHIM), ("clang-offload-bundler", _BUNDLER_SHIM)):
            p = shim / name
            p.write_text(body, encoding="utf-8")
            p.chmod(0o755)
        path.append(str(shim))
        info["shim_bin"] = str(shim)
    path.append(os.environ.get("PATH", ""))
    info["path"] = os.pathsep.join(p for p in path if p)
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    info["env"] = dict(os.environ, TMPDIR=str(work / "tmp"), PATH=info["path"])
    info["detect_root"] = str(detect)
    return info


def configure_args(cfg: Path, rocm: Path, ggml: Path, arch: str, info: dict) -> list:
    """The cmake configure of the build's own HIP line (saguaro.py's compile_engine_hip for the QFN target)
    plus the toolchain adaptations documented above."""
    return [shutil.which("cmake") or "cmake", "-S", str(REPO), "-B", str(cfg), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DMAYA_ENABLE_HIP=ON", "-DMAYA_ENABLE_CUDA=OFF",
            "-DMAYA_PREFILL_MMQ=ON", "-DMAYA_NATIVE_EXPERTS=ON", "-DMAYA_BUILD_TESTS=OFF",
            "-DSAGUARO_QFN=ON", "-DSAGUARO_QFN_HOST=OFF", f"-DCMAKE_HIP_ARCHITECTURES={arch}",
            f"-DCMAKE_HIP_COMPILER={info['clang']}", f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={info['detect_root']}",
            "-DCMAKE_PREFIX_PATH=" + ";".join(info["prefix"]),
            f"-DCMAKE_HIP_FLAGS={HIP_FLAGS}", f"-DCMAKE_CXX_FLAGS={CXX_FLAGS}",
            "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY",
            f"-DMAYA_GGML_DIR={ggml}", f"-DSAGUARO_QFN_GGML_DIR={ggml}",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]


def run_configure(cfg: Path, rocm: Path, ggml: Path, arch: str, info: dict, work: Path) -> Path:
    """Configure into cfg (wiped first - a stale cache is the #575 hazard), returning its compile database.
    Fails loudly with the configure's own tail when it does not come up."""
    if cfg.exists():
        shutil.rmtree(cfg)
    cfg.mkdir(parents=True)
    args = configure_args(cfg, rocm, ggml, arch, info)
    log = work / "configure.log"
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(args, cwd=str(REPO), env=info["env"], stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError("the CMake HIP configure failed - its tail:\n  " + "\n  ".join(tail)
                           + f"\n  (full log: {log.relative_to(REPO)})")
    db = cfg / "compile_commands.json"
    if not db.is_file():
        raise RuntimeError(f"the configure wrote no {db}")
    return db


# ---- the sweep -------------------------------------------------------------------------------------------
def entry_command(entry: dict) -> list:
    """The recorded compile with its -o OBJECT -c SOURCE turned into -fsyntax-only - the entry's own flags,
    nothing added (the -c/-o pair drops: a syntax pass writes no object)."""
    raw = entry.get("command") or " ".join(shlex.quote(a) for a in entry.get("arguments", []))
    cmd = shlex.split(raw)
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] == "-o":
            i += 2
            continue
        if cmd[i] == "-c":
            i += 1
            continue
        out.append(cmd[i])
        i += 1
    out.append("-fsyntax-only")
    return out


def _tree(rel: str) -> str:
    if rel.startswith(QFN_REL + "/"):
        return "engines/qfn"
    top = rel.split("/", 1)[0]
    return {"src": "src/", "models": "models/", "tests": "tests/", "tools": "tools/", "runtime": "runtime/"
            }.get(top, "ggml" if rel.startswith("..") else top)


def sweep(db: Path, jobs: int, tmp: Path) -> tuple:
    """(per-tree (ok, total), [(file, error lines)]) for every database entry run with -fsyntax-only."""
    entries = json.loads(db.read_text(encoding="utf-8"))
    env = dict(os.environ, TMPDIR=str(tmp))

    def one(entry):
        try:
            r = subprocess.run(entry_command(entry), capture_output=True, text=True,
                               cwd=entry["directory"], env=env, timeout=900)
        except subprocess.TimeoutExpired:
            return entry["file"], "TIMEOUT (900 s)"
        if r.returncode == 0:
            return None
        errs = [ln for ln in r.stderr.splitlines() if "error" in ln.lower()][:6]
        return entry["file"], "\n".join(errs) or r.stderr[-400:]

    counts, fails = {}, []
    with cf.ThreadPoolExecutor(max(1, jobs)) as pool:
        for entry, res in zip(entries, pool.map(one, entries)):
            rel = os.path.relpath(entry["file"], str(REPO))
            tree = _tree(rel)
            ok, total = counts.get(tree, (0, 0))
            counts[tree] = (ok + (res is None), total + 1)
            if res is not None:
                fails.append((rel, res[1]))
    return counts, fails


def default_jobs() -> int:
    """-j's default: min(8, cpus/4) (PLAN-tools-suite-fast.md) - the check's compiles are CPU-bound, and more
    than a quarter of the cores just contends."""
    return max(1, min(8, (os.cpu_count() or 4) // 4))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rocm", default=os.environ.get("SAGUARO_HIP_SYNTAX_ROCM") or os.environ.get("ROCM_PATH")
                    or "/opt/rocm")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--ggml", default=str(REPO / "third_party" / "llama.cpp"),
                    help="llama.cpp checkout (default third_party/llama.cpp)")
    ap.add_argument("-j", type=int, default=None,
                    help="parallel compiles (default min(8, cpus/4): the check's compiles are CPU-bound, and "
                         "more than a quarter of the cores just contends - PLAN-tools-suite-fast.md)")
    ap.add_argument("--build-dir", default=str(REPO / "scratch" / "hip-syntax"),
                    help="the configure's folder (wiped each run); its stand-ins and temp files live under it")
    a = ap.parse_args()
    if a.j is None:                       # (PLAN-tools-suite-fast.md: -j defaults to min(8, cpus/4) unless given)
        a.j = default_jobs()
    rocm, ggml, work = Path(a.rocm).absolute(), Path(a.ggml).absolute(), Path(a.build_dir).absolute()
    work.mkdir(parents=True, exist_ok=True)

    bad = scan_missing_gpu_runtime_links(REPO)
    if bad:
        for name, src in bad:
            print(f"FAIL {QFN_REL}: {name} - {src} reaches <cuda_runtime.h>, the target does not link "
                  f"${{_strata_gpu_runtime_target}} (or a target whose interface carries it)")
        print(f"{len(bad)} engine librar{'y' if len(bad) == 1 else 'ies'} of the HIP build reach "
              f"<cuda_runtime.h> without the GPU runtime target's interface - the beta.11 strata_exec class")
        return 1
    if not (ggml / "ggml" / "include").is_dir():
        print(f"FAIL --ggml: no llama.cpp checkout at {ggml} (the build's ggml comes from it; pass the pin's)")
        return 1
    if shutil.which("cmake") is None:
        print("FAIL CMake not on PATH (the check configures the build's own CMakeLists)")
        return 1
    try:
        info = prepare(rocm, work)
        db = run_configure(work / "configure", rocm, ggml, a.arch, info, work)
    except (FileNotFoundError, RuntimeError, OSError) as e:
        print(f"FAIL {e}")
        return 1
    counts, fails = sweep(db, a.j, work / "tmp")
    for rel, msg in fails:
        print(f"FAIL {rel}\n{msg}\n")
    line = ", ".join(f"{tree} {ok} of {total}" for tree, (ok, total) in sorted(counts.items()))
    print(line + f" HIP compiles clean for {a.arch}" + ("" if not fails else f", {len(fails)} FAIL"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())