"""tools/check_non_linux.py - the Mac build must LINK - and its stub set must still COMPILE: three phases, all
cheap enough to run on mangonel before a merge.

Phase 1 - the stubs.  On 12-05 a numa_bind signature change (engines/qfn/src/platform/numa.cpp, a Linux-only edit)
was found only on the Mac: the header's declaration and the Linux definition took the new parameter, the `#else` stub
kept the old one, and the macOS link failed there and nowhere else - a stub that drifts is legal C++ (the old-signature
stub is an overload of the declaration, not a conflict), so nothing on a Linux box said a word.  .github/workflows/
macos.yml builds the Metal engine on GitHub's runners; this is the cheap local half of the same catch.

The set is the Mac build's own: the src/platform/ and src/core/ entries of the Metal host sets in
engines/qfn/cmake/qfn_host_sources.cmake (MU-8: the one source list - parsed, so a source added to the Metal
build is checked without touching this file).  Each is compiled twice with the Metal build's host flags - the
metal_compat stub headers first on the include path (as engines/qfn/cmake/backend_metal.cmake puts them),
SAGUARO_NATIVE_EXPERTS=1, SAGUARO_GPU_METAL=1, the same
STRATA_VERSION define - once as it lands (the Linux world: `#if defined(__linux__)` definitions) and once with
-U__linux__ (the non-Linux world: the `#else` stubs, the world a Mac compiles).  The defined external symbols of the
two objects are compared, filtered to the strata:: namespaces (mangled-name prefix): a symbol whose signature differs
between the two worlds - a Linux definition whose stub was not updated, a stub with no Linux counterpart - is the
12-05 break and a FAIL.  A source that no longer compiles in the non-Linux world is a FAIL too (the Mac build breaks
at the compile instead of the link); one that fails only in the Linux world is named (the real Linux build takes the
real CUDA headers, this one the stubs, so that world is the control, not the verdict).  A source that includes
ggml.h (core/mtp.cpp) needs a llama.cpp checkout for its headers: --ggml-dir, $SAGUARO_GGML_DIR or
third_party/llama.cpp, and a source skipped for want of one is named, not hidden - the qfn-metal CI job compiles it
with the real ggml.  No compiler on the box: this phase SKIPs (the gate runs this as a pre-check and must not refuse
a host over a missing toolchain).  CPU only: nothing is run, nothing touches a GPU.

Phase 2 - the backend definitions, the catch 1.3.11-rc2 got past.  Phase 1 compares the symbols the two host worlds
DEFINE; a kernel entry point the shared code CALLS but that no backend DEFINES is undefined in both worlds alike -
nm --defined-only never shows it - so the comparison passes while the Mac's LINK fails: rc2's core/native_dense.cpp
and core/verify.cpp call hc_p40_pack, hc_p40_forget, router_plan_p40 and native_q8_0_sm60_pack_exact, whose bodies
are CUDA-only (fused_gr.cu, native_router.cu, native_mmvq.cu), and rc2's Metal source set defined none of them (the
fix, rc3: engines/qfn/metal/src/engine/stubs_1311.cpp).  Phase 2 asks of every free function declared in
engines/qfn/include/saguaro_qfn/kernels/*.hpp: does every backend that can see a call to it also define it?

The Metal side's caller set is the one the Mac's link actually sees, so it is compiled, not guessed: every source
of the Metal build's host library - the whole Metal host sets of engines/qfn/cmake/qfn_host_sources.cmake
(MU-8's one source list) parsed from that file, plus
src/program/generate.cpp, its strata executable - is compiled in phase 1's non-Linux world (-U__linux__: the
`#else` stubs, the world a Mac compiles as far as this box can pose it) and at -O2, the level the Mac build uses
(CMAKE_BUILD_TYPE=Release), and nm --undefined-only over the objects is the reference set.  -O2 matters: the
compiler drops the calls the Mac build never emits - the ones behind a backend's early return (verify.cpp's
`#if defined(SAGUARO_GPU_METAL) ... return ...; #endif`) and the ones a constant folds away (fuse_convab_on() is
false off HIP, so -O2 erases the gdn_conv_ab_multi call it guards) - and what nm still lists is exactly what the
linker resolves.  __APPLE__ is not defined on top: against glibc's headers that chimera fails where neither real
world does (thread_name.hpp's Apple branch calls the pthread_setname_np Apple's libSystem declares).  Three
verdicts are this box's limit, named and skipped, never hidden - the qfn-metal CI job compiles them with the real
ggml and SDK: a source that includes ggml.h with no checkout; one that includes a header only another system
provides (a header the tree HAS is a FAIL, not a skip - the check's own include list lacks the path that
resolves it, PLAN-old-compiler-gate item 5); one that does not compile here but does as it lands (a platform header, kernels/cpu/pool_affinity_
linux.hpp, declares nothing for it in a world that is neither __linux__ nor __APPLE__).  One that fails in both
is a FAIL (the Mac build would break at the compile); with no compiler on the box the Metal side SKIPs, named,
and the other side still runs.  The Metal side's definitions are a textual parse (the Mac's toolchain is not here
to ask): metal/src/** (the GLOB, .mm included - the Mac compiles what this box cannot), the host set,
generate.cpp, and the inline definitions of engines/qfn/include/saguaro_qfn/**.  The CUDA and HIP side - the HIP build
compiles the same .cu sources as CUDA - cannot be compiled here (no CUDA or HIP toolkit), so it stays textual:
every source under engines/qfn/src that calls a declared name must find it defined under src or inline in a
header.

A gap is a FAIL naming the symbol, the backend and the caller - the rc2 break, caught on the box with the checkout.
The textual half is named as such: a definition reached only through a macro it does not expand (the KGX dispatch
lists), a call written with explicit template arguments and a namespace-scope static initializer's call are outside
its view.  The nm half is exact to the reference, at name level (overloads and same-named members are one name),
and it tells the declared set's one ambiguous leaf - block_bytes, in dp4a and in sm75mma - apart by the symbol's
qualified name, where the textual half's leaf match cannot.

Phase 3 - the stub set's syntax, the catch 1.4.0-beta.11 got past.  The kernel library's sources - the
src/engine/*.cpp GLOB of engines/qfn/cmake/backend_metal.cmake (strata_metal_kernels): stubs.cpp, generated by
metal/tools/gen_stubs.py from the Mac's failed link, and the hand-written stub files beside it - define the
out-of-line members of the shared classes (strata::prefill::Gemm and the rest) whose declarations live in
engines/qfn/include/saguaro_qfn/**.  A CUDA-side change to a declaration the stub does not follow is silent on Linux:
nothing here compiles the stub file at all, and an out-of-line member definition whose signature no longer matches
its class declaration is an error only where declaration and definition are compiled together - the Mac's build.
(1.4.0-beta.11: Gemm::native gained tensor_name at gemm.hpp:70, engines/qfn/metal/src/engine/stubs.cpp kept the
old one, and the Mac's link broke - the fix b4964f326; the same member took the same parameter on 1.3.13 and
twice on int-14l.)  Each source is compiled here with -fsyntax-only against the shared headers - metal_compat's
stub headers first on the include path, as the Metal build puts them, -U__linux__, the world a Mac compiles, the
same defines as the phases above: a member stub that drifted from its declaration fails here ("no declaration
matches"), where the Mac would break at the compile instead of the link.  A source that includes a header only
another system provides (stream.cpp's <sys/sysctl.h>, window.cpp's <mach-o/dyld.h> - macOS system headers, which
the Metal build's own shims do not cover) is a named SKIP, as phase 2 names them; one that fails in both worlds
is a FAIL.  stubs.cpp is
GENERATED: a fail on it names the regeneration path (gen_stubs.py reads the Mac's failed link and clang++'s AST,
neither on this box - or, as b4964f326 did, the stale line brought in step with the header by hand).  A free
function whose declaration grew a defaulted parameter leaves the stub a legal overload (the shared_expert_multi
and kv_stream_reset shape): -fsyntax-only passes it, only the Mac's link catches it, and phase 2's name-level
comparison does not see the signature - disclosed here, not hidden.  No compiler on the box: the phase SKIPs.

    python tools/check_non_linux.py [repo] [--ggml-dir DIR] [--defs-only]
        # exit 1 on a stub mismatch, a stub that no longer compiles, a kernel-library source that no longer
        # compiles against the shared headers, or a backend-definition gap

Every run takes its own work folder - a fresh tempfile.mkdtemp under the tree's scratch/ - holding the phases'
objects and its stub-header copy, removed when the run ends: two gates started at once from the same tree (12-18:
mangonel and paul, beta.5) never share a file, where they used to overwrite each other's .o under
scratch/check-non-linux and the gate refused to deploy on an nm failure the other run had caused.  Exit code 0 clean
(or a phase SKIP), 1 a FAIL of either phase.
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# the mangled-name prefix of everything in the strata:: namespaces (a nested name's first component, 6strata);
# std's and __gnu_cxx's weak symbols - which may mention a strata type as a template argument - start _ZNSt /
# _ZN9__gnu_cxx / _ZSt... and never match, which is the point: their instantiations differ between the two worlds
# with the code, and they are not the engine's interface.
STRATA_SYM = re.compile(r"^_Z[A-Za-z]*6strata")
# MU-8: the Mac build's host sources come from engines/qfn's one source list - the sets below, assembled by
# engines/qfn/cmake/backend_metal.cmake into strata_metal_host.  (The list(APPEND) continuations and the old
# metal/CMakeLists.txt's own stamp of sources are gone with that project.)
QFN_SOURCES_CMAKE = Path("engines/qfn/cmake/qfn_host_sources.cmake")
QFN_SET_RE = re.compile(r"set\((SAGUARO_QFN_SRC_[A-Z0-9_]+)\b(.*?)\)", re.S)
METAL_HOST_SETS = ("SAGUARO_QFN_SRC_CORE", "SAGUARO_QFN_SRC_ENGINE", "SAGUARO_QFN_SRC_ENGINE_METAL",
                   "SAGUARO_QFN_SRC_PREFILL_HOST", "SAGUARO_QFN_SRC_NGRAM", "SAGUARO_QFN_SRC_SPEC",
                   "SAGUARO_QFN_SRC_TURBO", "SAGUARO_QFN_SRC_SCHED", "SAGUARO_QFN_SRC_SCHED_GPU",
                   "SAGUARO_QFN_SRC_PLATFORM", "SAGUARO_QFN_SRC_OBS", "SAGUARO_QFN_SRC_MODEL",
                   "SAGUARO_QFN_SRC_MEM", "SAGUARO_QFN_SRC_SERVE", "SAGUARO_QFN_SRC_CONV",
                   "SAGUARO_QFN_SRC_EXEC", "SAGUARO_QFN_SRC_METAL_EXTRA")
GGML_INCLUDE = re.compile(rb"#\s*include\s*[<\"]ggml[\./]")


def find_repo(argv_repo: str | None) -> Path:
    return Path(argv_repo).resolve() if argv_repo else Path(__file__).resolve().parents[1]


def metal_host_entries(repo: Path) -> list:
    """Every source the Mac build's host library (strata_metal_host) compiles: the Metal host sets of
    engines/qfn/cmake/qfn_host_sources.cmake (MU-8's one source list), in the sets' order, a source listed twice
    checked once.  Comments are stripped before each set's closing parenthesis is looked for (the sets' own
    comments carry parentheses)."""
    cmake = repo / QFN_SOURCES_CMAKE
    if not cmake.is_file():
        raise SystemExit(f"check_non_linux: {cmake} is not in the tree - the Mac build's source list moved; "
                         "update this check to follow it")
    text = cmake.read_text(encoding="utf-8")
    text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    sets = {m.group(1): m.group(2).split() for m in QFN_SET_RE.finditer(text)}
    missing = [v for v in METAL_HOST_SETS if v not in sets]
    if missing:
        raise SystemExit(f"check_non_linux: {cmake} has no set(...) for {', '.join(missing)} - the Mac build's "
                         "source list moved; update this check to follow it")
    srcs, seen = [], set()
    for var in METAL_HOST_SETS:
        for rel in sets[var]:
            path = (repo / "engines/qfn" / rel).resolve()
            if not path.exists():
                raise SystemExit(f"check_non_linux: {QFN_SOURCES_CMAKE} lists {rel} (in {var}), which is not "
                                 "in the tree")
            if path not in seen:
                seen.add(path)
                srcs.append(path)
    return srcs


def host_sources(repo: Path) -> list:
    """The Mac build's platform/ and core/ sources: the src/platform/ and src/core/ entries of the Metal host
    sets in engines/qfn/cmake/qfn_host_sources.cmake."""
    return [p for p in metal_host_entries(repo)
            if p.is_relative_to((repo / "engines/qfn/src/platform").resolve())
            or p.is_relative_to((repo / "engines/qfn/src/core").resolve())]


def ggml_dir(repo: Path, arg: str | None) -> Path | None:
    """A llama.cpp checkout for the ggml headers (core/mtp.cpp's `#include "ggml.h"`): --ggml-dir, then
    $SAGUARO_GGML_DIR, then third_party/llama.cpp where the CI workflows check it out."""
    for cand in (arg, os.environ.get("SAGUARO_GGML_DIR"), str(repo / "third_party/llama.cpp")):
        if cand and (Path(cand) / "ggml/include/ggml.h").exists():
            return Path(cand)
    return None


def defined_strata_symbols(obj: Path) -> set:
    """The STRONG external symbols the object defines, in the strata:: namespaces (nm's T/D/B/R).  Weak symbols
    (W/V: the header's inline functions, guard variables) are not compared: a header-only function that exists in
    one world and not the other is a `#if defined(__linux__)` inside a header - legitimate, and the Mac never calls
    it - while the 12-05 break was a strong definition in a .cpp whose stub drifted."""
    p = subprocess.run(["nm", "--defined-only", "--extern-only", str(obj)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"check_non_linux: nm failed on {obj}:\n{p.stderr}")
    out = set()
    for line in p.stdout.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[-2] not in ("T", "D", "B", "R"):
            continue
        name = fields[-1]
        if STRATA_SYM.match(name):
            out.add(name)
    return out


def demangle(names: set) -> list:
    if not names:
        return []
    p = subprocess.run(["c++filt"], input="\n".join(sorted(names)), capture_output=True, text=True)
    if p.returncode != 0:
        return sorted(names)
    return p.stdout.splitlines()


def compiler() -> str | None:
    for c in ("c++", "g++", "clang++"):
        path = shutil.which(c)
        if path:
            return path
    return None


def stub_include_dir(repo: Path, work: Path) -> Path:
    """metal_compat's stub headers, copied into this run's work folder (the check writes nothing into the
    tree's own folders, and nothing a parallel run shares).  On x86 the two intrinsics stubs are left out of the copy: metal_compat/immintrin.h and
    cpuid.h hold the arm64 spellings (a Mac is arm64, where the real immintrin.h does not exist), and this box's
    assembler refuses them - the compiler's real x86 headers are the ones both worlds want here.  On arm64 Linux
    they are the only ones that exist and their asm assembles, so the copy is whole."""
    src = repo / "engines/qfn/metal/include/metal_compat"
    dst = work / "stubs"
    if dst.exists():
        shutil.rmtree(dst)
    machine = platform.machine().lower()
    x86 = machine.startswith(("x86", "i386", "i486", "i586", "i686"))
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("immintrin.h", "cpuid.h") if x86 else None)
    return dst


def host_includes(path: Path, base: dict, ggml: Path | None) -> list:
    """The include paths the Metal build's host sources compile under: metal_compat's stubs first (as
    engines/qfn/cmake/backend_metal.cmake puts them), then the tree's own headers, then a llama.cpp checkout's when
    there is one.  Both phases compile the same sources with the same paths; qfn comes from the repo, not the
    source's depth (the host set reaches src/kernels/cpu/, one deeper than phase 1's platform/ and core/)."""
    qfn = base["repo"] / "engines" / "qfn"
    repo = base["repo"]
    # (mac-sampling-14: the repo root's include/ (arch_rows_generated.hpp) and the runtime's header-only libraries
    #  the shared sources read - mem_route.hpp -> saguaro/mem; saguaro_qfn/kernels/sampler.hpp aliases saguaro/sample,
    #  and the Mac sampling's host_sampler.hpp reads its rng; MU-5: runtime/mem itself, as engines/qfn/cmake/backend_metal.cmake
    #  puts it PUBLIC, for the shared sources' platform/mac/mac_memory.hpp)
    # (old-compiler-gate 5: the repo root's src/ - generate.cpp reaches the tree's JSON reader through it
    #  ("strata_fmt/sf_json.h" = src/strata_fmt/sf_json.h), the way the qfn build's own strata target puts it
    #  (engines/qfn/CMakeLists.txt's target_include_directories(strata PRIVATE .../../../src)); without it the
    #  include resolved nowhere and generate.cpp was skipped for a header the tree has.  And the runtime's
    #  include directories generate.cpp's own target carries - platform/include's saguaro/platform/lock.hpp
    #  (p3-memory-modes) and conv/include's saguaro/conv/claims.hpp (p3-grow-path), the qfn build's
    #  include_directories / target_include_directories(strata PRIVATE ...) paths this list did not have)
    inc = [f"-I{d}" for d in (base["stubs"], qfn / "metal/include", qfn / "include",
                              qfn / "src", qfn / "src" / "core", qfn / "third_party/ggml",
                              repo / "include", repo / "src",
                              repo / "runtime" / "mem" / "include",
                              repo / "runtime" / "mem", repo / "runtime" / "sample" / "include",
                              repo / "runtime" / "platform" / "include",
                              repo / "runtime" / "conv" / "include")]
    if ggml is not None:
        inc += [f"-I{ggml / 'ggml/include'}", f"-I{ggml / 'ggml/src'}", f"-I{ggml / 'ggml/src/ggml-cpu'}"]
    return inc


MISSING_HEADER_RE = re.compile(r"fatal error:\s*'?([^'\n:]+?)'?:\s*No such file or directory")


def header_in_tree(repo: Path, name: str) -> Path | None:
    """The tree's file an unresolved #include names - the name as the include wrote it, matched as a path suffix
    under the repo's source roots ("strata_fmt/sf_json.h" is src/strata_fmt/sf_json.h) - or None.  A missing
    header that is in the tree is the check's own include list's gap, not a header only another system provides:
    it is a FAIL, never a skip (PLAN-old-compiler-gate item 5)."""
    name = name.strip().strip("'\"")
    if not name or name.startswith(("/", "<")) or "\\" in name:
        return None
    tail = Path(name)
    for root in (repo / "src", repo / "include", repo / "engines", repo / "runtime"):
        if not root.is_dir():
            continue
        try:
            for p in root.rglob(tail.name):
                parts = p.parts
                if p.is_file() and len(parts) >= len(tail.parts) \
                        and parts[-len(tail.parts):] == tuple(tail.parts):
                    return p
        except OSError:
            continue
    return None


def check_one(args) -> tuple:
    """(path, status, detail): status ok / fail / skip.  Both worlds compiled and their strata:: symbols
    equal: ok.  Anything else: fail, with the differing symbols or the compiler's first lines.  A ggml source
    with no checkout: skip.  A failure of the check's own machinery is this source's fail, never the run's."""
    try:
        return _check_one(args)
    except SystemExit as e:
        return args[0], "fail", str(e)
    except Exception as e:  # noqa: BLE001 - a broken nm or a vanished object is that source's verdict
        return args[0], "fail", f"the check itself failed: {e}"


def _check_one(args) -> tuple:
    path, out_dir, base, ggml = args
    if GGML_INCLUDE.search(path.read_bytes()) and ggml is None:
        return path, "skip", "includes ggml.h and no llama.cpp checkout was found (--ggml-dir, " \
                             "$SAGUARO_GGML_DIR, third_party/llama.cpp)"
    inc = host_includes(path, base, ggml)
    objs = {}
    for world, extra in (("linux", []), ("non-linux", ["-U__linux__"])):
        obj = Path(out_dir) / f"{path.stem}-{world}.o"
        cmd = [base["cc"], "-std=c++20", "-O0", "-x", "c++", "-c",   # (-x c++: device.cu / pinned.cu compile as
               # C++ on the Metal build too - its CMakeLists sets LANGUAGE CXX for them - and g++ otherwise
               # ignores a file by its extension)
               "-DSAGUARO_NATIVE_EXPERTS=1", "-DSAGUARO_GPU_METAL=1", "-DSTRATA_VERSION=\"0-check\"",
               *inc, *extra, str(path), "-o", str(obj)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            first = "\n  ".join([ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][:6])
            if world == "non-linux":
                return path, "fail", f"the non-Linux world - the one a Mac compiles - does not compile:\n  {first}"
            # the Linux world under the check's stub headers: the real Linux build takes the real CUDA headers,
            # so this world's compile is the control's, not the verdict's - named, and the comparison is skipped
            return path, "skip", (f"the Linux world does not compile under the check's stub headers (the real "
                                  f"Linux build takes the real CUDA headers); its stubs were not compared:\n  {first}")
        objs[world] = obj
    linux, non_linux = defined_strata_symbols(objs["linux"]), defined_strata_symbols(objs["non-linux"])
    if linux == non_linux:
        return path, "ok", ""
    only_linux, only_non = linux - non_linux, non_linux - linux
    lines = []
    for world, names in (("the Linux world defines", only_linux), ("the non-Linux world defines", only_non)):
        for name in demangle(names):
            lines.append(f"  {world} but it does not: {name}")
    return path, "fail", "the two worlds do not define the same strata:: symbols:\n" + "\n".join(lines)


# ---- phase 2: the backend definitions (1.3.11-rc2's Metal link failure) ------------------------------------------
# The module docstring's phase 2.  Two halves: the Metal side's caller set is compiled - the host sources in the
# Mac's world at -O2, their undefined strata::kernels symbols via nm, the reference set the Mac's link sees - and
# everything else is a textual parse (the declared set, both definition sets, the CUDA/HIP side's callers): the
# Mac's and AMD's toolkits are not here to ask.  No Apple toolchain, no GPU: gaps out.

SOURCE_EXTS = frozenset({".cpp", ".cu", ".c", ".cc", ".cxx", ".mm", ".inc", ".cuh", ".hpp", ".h", ".hh", ".in"})
COMPILED_EXTS = frozenset({".cpp", ".cu", ".c", ".cc", ".cxx", ".mm", ".inc"})   # the sources a build compiles
HEADER_EXTS = frozenset({".hpp", ".h", ".hh", ".cuh", ".inc"})
CPP_KEYWORDS = frozenset("""alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t
char32_t char8_t class compl concept const constinit consteval const_cast continue co_await co_return co_yield
decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if
inline int long mutable namespace new noexcept not not_eq offsetof operator or or_eq private protected public
register reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch
template this throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while
xor xor_eq""".split())
TYPE_KEYWORDS = frozenset({"struct", "class", "union", "enum"})
# comments and string / char / raw-string bodies blanked (newlines kept, offsets unchanged), so no scanner below
# ever sees a name inside a comment or a literal; a quote left unterminated on its line matches nothing, so a stray
# apostrophe in a #error's text cannot eat the code after it
STRIP_RE = re.compile(r'R"([^\s\\()]*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.S)
DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", re.M)
TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\{|\}|[;)\]]")
OPEN_PAREN_RE = re.compile(r"\s*\(")
# a namespace header opening a brace block: the path it names, looked for in the (short) window before a '{'
NS_OPEN_RE = re.compile(r"namespace\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*$")
# the mangled-name prefix of everything in strata::kernels (a nested name's components: 6strata, 7kernels)
KERNEL_SYM = re.compile(r"^_ZN6strata7kernels")


def strip_cpp(text: str) -> str:
    """The text with every comment and string / char / raw-string body blanked to spaces (newlines kept, so the
    offsets and the line numbers of everything else survive)."""
    return STRIP_RE.sub(lambda m: "".join(c if c == "\n" else " " for c in m.group(0)), text)


def line_index(text: str) -> tuple:
    """(line-start offsets, per-line directive flags): the offsets for the line numbers, and which lines are
    preprocessor lines - a # line and the lines its backslash continuations carry - which no scanner reads."""
    starts = [0]
    starts += [m.end() for m in re.finditer("\n", text)]
    directives, cont = [], False
    for line in text.split("\n"):
        s = line.strip()
        is_dir = cont or s.startswith("#")
        directives.append(is_dir)
        cont = is_dir and s.endswith("\\") and not s.endswith("\\\\")
    return starts, directives


def match_paren(text: str, open_at: int):
    """The offset of the ')' matching the '(' at open_at, or None."""
    depth, n = 0, len(text)
    for i in range(open_at, n):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    return None


def declarator_kind(stripped: str, close_at: int) -> str:
    """'def' / 'decl' / 'call' for a NAME( whose parameter list closed at close_at: a '{' before any ';' opens
    the body (a definition), a ';' is a declaration, and a window opening on ')', ',' or ']' is a call - an
    enclosing expression's, a macro wrapping the call."""
    window = stripped[close_at + 1:close_at + 401]
    w = window.lstrip()
    if w[:1] in (")", ",", "]"):
        return "call"
    b, c = window.find("{"), window.find(";")
    if b != -1 and (c == -1 or b < c):
        return "def"
    return "decl"


FRAME_NS, FRAME_FN, FRAME_TYPE = 0, 1, 2


def scan_text(stripped: str, starts: list, directives: list, candidates: set | None):
    """One sequential pass over a stripped text with a stack of brace frames - namespace, function body, type
    body - so every name is read where it stands, not by an absolute brace depth (the sources nest namespaces:
    `namespace strata::kernels { namespace SAGUARO_KGEO_NS { namespace { ... } } }`, and a definition at the
    third brace is no more a call than one at the first).  The preprocessor lines are skipped whole - a macro
    body's braces are not this file's frames - and so are the names reached through . / ->.

    candidates None (a header - the declared set): {name: (offset, inline, path)} for the free functions the header
    declares or defines inline at namespace scope, path the `namespace ...` chain they stand in ("" at file scope);
    the struct / class / union / enum bodies and the function
    bodies are suppressed there (what stands inside them is a member or a call, not a declaration of a free
    function), and so is a ::-qualified name (a declaration is never qualified; a qualified name in a header is
    a member's or another namespace's).

    candidates a set (a source): {name: {"defs": [lines], "calls": [lines]}} for those names - a name inside a
    function body is a call, a name at namespace scope whose '{' follows is a definition and its ';' a
    declaration (ignored - neither), a name directly inside a type body a member's declaration (ignored), and a
    &NAME reference a call wherever it stands (a dispatch table).  A ::-qualified name is kept here: the shared
    code calls the kernels as strata::kernels::name(...) and defines them strata::kernels::name(...) too."""
    out = {}
    stack = []                          # (frame kind, the namespace path a FRAME_NS frame opens - "" for none)
    pending = 0       # 0 none, 1 a type keyword awaits its '{', 2 a definition awaits its '{'
    last = ""
    want = candidates is not None
    for m in TOKEN_RE.finditer(stripped):
        if directives[bisect.bisect_right(starts, m.start()) - 1]:
            continue
        tok = m.group(0)
        if tok == "{":
            if pending == 1:
                stack.append((FRAME_TYPE, ""))
            elif pending == 2 or last in (")", "]", "else", "do", "try", "catch", "noexcept"):
                # a definition's body, a lambda's, a control's, or a try / else / do block's: what stands
                # inside is a call (the keywords reach here with no ')' before the '{': last is the keyword)
                stack.append((FRAME_FN, ""))
            else:
                nm = NS_OPEN_RE.search(stripped, max(0, m.start() - 200), m.start())
                stack.append((FRAME_NS, nm.group(1) if nm else ""))
            pending = 0
            last = tok
        elif tok == "}":
            if stack:
                stack.pop()
            last = tok
        elif tok == ";":
            pending = 0
            last = tok
        elif tok in (")", "]"):
            last = tok                     # a parameter list's or a lambda's: a '{' after one opens a body
        else:
            last = tok
            if tok in TYPE_KEYWORDS:
                pending = 1
                continue
            if tok in CPP_KEYWORDS or tok.startswith("__"):
                continue
            s = m.start()
            if s and (stripped[s - 1] == "." or stripped[max(0, s - 2):s].endswith("->")
                      or (not want and stripped[max(0, s - 2):s].endswith("::"))):
                continue
            pm = OPEN_PAREN_RE.match(stripped, m.end())
            if pm is None:
                continue
            close = match_paren(stripped, pm.end() - 1)
            if close is None:
                continue
            kind = declarator_kind(stripped, close)
            top = stack[-1][0] if stack else FRAME_NS
            if kind == "def":
                pending = 2               # whatever its frame: the '{' that follows opens a suppressed body
            if not want:
                if top != FRAME_NS or kind == "call":
                    continue
                path = "::".join(p for k, p in stack if k == FRAME_NS and p)
                out.setdefault(tok, (s, kind == "def", path))
            else:
                if tok not in candidates:
                    continue
                line = bisect.bisect_right(starts, s)
                rec = out.setdefault(tok, {"defs": [], "calls": []})
                if top == FRAME_FN:
                    rec["calls"].append(line)
                elif top == FRAME_TYPE:
                    continue              # a member's declaration or definition, not the free function's
                elif kind == "def":
                    rec["defs"].append(line)
                elif kind == "call":
                    rec["calls"].append(line)
    if want:
        for m in re.finditer(r"(?<!&)&\s*([A-Za-z_]\w*)\b", stripped):
            name = m.group(1)
            if name not in candidates:
                continue
            s = m.start(1)
            if s and (stripped[s - 1] == "." or stripped[max(0, s - 2):s].endswith("->")):
                continue
            if directives[bisect.bisect_right(starts, s) - 1]:
                continue
            out.setdefault(name, {"defs": [], "calls": []})["calls"].append(bisect.bisect_right(starts, s))
    return out


def host_sources_full(repo: Path) -> list:
    """Every source the Mac build's host library compiles: metal_host_entries() - the whole Metal host sets of
    engines/qfn/cmake/qfn_host_sources.cmake (MU-8's one source list).  host_sources() above takes only its
    platform/ and core/ entries (phase 1's set, the 12-05 numa_bind class); phase 2 needs the whole set -
    prefill/, spec/, kernels/, ngram/ included - because the callers it checks are the sources the Metal build
    links."""
    return metal_host_entries(repo)


def tree_files(root: Path, exts: frozenset) -> list:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in exts)


def undef_kernel_symbols(obj: Path) -> list:
    """The mangled undefined symbols of one host object that name something in strata::kernels - the references
    the Mac's link would have to resolve out of the Metal source set (nm --undefined-only: U and weak w alike)."""
    p = subprocess.run(["nm", "--undefined-only", str(obj)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"check_non_linux: nm failed on {obj}:\n{p.stderr}")
    out = []
    for line in p.stdout.splitlines():
        fields = line.split()
        if fields and KERNEL_SYM.match(fields[-1]):
            out.append(fields[-1])
    return out


def demangle_map(names: set) -> dict:
    """{mangled: demangled} for a batch through c++filt (line order preserved); the mangled name itself when
    c++filt is unavailable."""
    if not names:
        return {}
    names = sorted(names)
    p = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True)
    if p.returncode != 0:
        return {n: n for n in names}
    return dict(zip(names, p.stdout.splitlines()))


def compile_metal_one(args) -> tuple:
    """(path, status, detail): status ok / fail / skip as check_one's; on ok the detail is the object's path.
    A failure of the check's own machinery is this source's fail, never the run's."""
    try:
        return _compile_metal_one(args)
    except SystemExit as e:
        return args[0], "fail", str(e)
    except Exception as e:  # noqa: BLE001 - a broken nm or a vanished object is that source's verdict
        return args[0], "fail", f"the check itself failed: {e}"


def _compile_metal_one(args) -> tuple:
    path, out_dir, base, ggml = args
    if GGML_INCLUDE.search(path.read_bytes()) and ggml is None:
        return path, "skip", "includes ggml.h and no llama.cpp checkout was found (--ggml-dir, " \
                             "$SAGUARO_GGML_DIR, third_party/llama.cpp)"
    inc = host_includes(path, base, ggml)
    rel = path.relative_to(base["repo"])
    stem = rel.with_suffix("").as_posix().replace("/", "_")
    defines = ["-DSAGUARO_NATIVE_EXPERTS=1", "-DSAGUARO_GPU_METAL=1", "-DSTRATA_VERSION=\"0-check\""]
    obj = Path(out_dir) / f"{stem}-metal-o2.o"
    cmd = [base["cc"], "-std=c++20", "-O2", "-x", "c++", "-c",   # -O2, the level the Mac build uses
           # (CMAKE_BUILD_TYPE=Release): at it the compiler folds the calls the Mac never emits away - the ones
           # behind a backend's early return, the ones a constant - and the object's undefined symbols are the
           # reference set the Mac's link sees.  (-x c++: as in phase 1, the .cu sources compile as C++.)
           *defines, *inc, "-U__linux__", str(path), "-o", str(obj)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode == 0:
        return path, "ok", str(obj)
    first = "\n  ".join([ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][:6])
    if re.search(r"fatal error:.*No such file or directory", p.stdout + p.stderr):
        # a header only another system provides (<mach/mach.h> on a Mac): this box's limit, named as the
        # ggml ones are, not a break of the tree - the qfn-metal CI job compiles it with the real SDK.  A
        # header the tree HAS is no such limit: the check's own include list lacks the path that resolves
        # it, and a skip there would hide a real gap (PLAN-old-compiler-gate item 5 - generate.cpp was
        # skipped for src/strata_fmt/sf_json.h, which is in the tree), so it is a FAIL naming the file.
        m = MISSING_HEADER_RE.search(p.stdout + p.stderr)
        in_tree = header_in_tree(base["repo"], m.group(1)) if m else None
        if in_tree is not None:
            return path, "fail", (f"includes {m.group(1).strip()}, which is in the tree "
                                  f"({in_tree.relative_to(base['repo'])}): the check's include list lacks the "
                                  f"path that resolves it - a skip would hide it:\n  " + first)
        return path, "skip", ("includes a header this box does not have (the Mac's SDK provides it; the "
                              "qfn-metal CI job compiles it with the real SDK):\n  " + first)
    # a name or a type this box's world cannot place: retry as it lands - the same flags with __linux__ in.
    # A source that compiles there is fine in the worlds that exist, and this box's Mac-approximation world
    # (no __linux__, and no __APPLE__ either - against glibc's headers that chimera fails where neither real
    # world does: thread_name.hpp's Apple branch calls the pthread_setname_np Apple's libSystem declares)
    # leaves its platform headers empty - kernels/cpu/pool.cpp's pool_affinity_linux.hpp takes neither its
    # __linux__ nor its __APPLE__ branch.  Named skip, references unchecked here; the CI job compiles it.
    obj2 = Path(out_dir) / f"{stem}-aslanded-o2.o"
    cmd2 = [base["cc"], "-std=c++20", "-O2", "-x", "c++", "-c", *defines, *inc, str(path), "-o", str(obj2)]
    p2 = subprocess.run(cmd2, capture_output=True, text=True)
    if p2.returncode == 0:
        return path, "skip", ("compiles as it lands but not in this box's Mac-approximation world: a platform "
                              "header declares nothing for it there (its __linux__ / __APPLE__ code has no "
                              "branch this world takes); its Mac-world references are not checked here - the "
                              "qfn-metal CI job compiles it with the real SDK:\n  " + first)
    return path, "fail", (f"the Mac's world does not compile it, nor the as-landed world under the check's "
                          f"headers:\n  {first}")


def resolve_kernel_symbol(demangled: str, declared_paths: dict, candidates: set, ambiguous: set):
    """The declared-set name a demangled undefined symbol references, or None.  The qualified name first - the
    declared set's one ambiguous leaf, block_bytes in dp4a and in sm75mma, told apart - then an unqualified
    strata::kernels::NAME whose leaf is declared once.  A member's or a deeper nested namespace's symbol (a
    PleTable::open, a kernels::cpu::expert_layout) is not one of the declared free functions."""
    head = demangled.split("(")[0].split("<")[0]
    head = re.sub(r"\[abi:[^\]]*\]$", "", head)
    if head in declared_paths:
        return declared_paths[head]
    parts = head.split("::")
    if len(parts) == 3 and parts[0] == "strata" and parts[1] == "kernels" \
            and parts[2] in candidates and parts[2] not in ambiguous:
        return parts[2]
    return None


def backend_definition_gaps(repo: Path, cc: str | None, ggml_arg: str | None, work: Path | None = None) -> tuple:
    """(gaps, n_declared, n_referenced, skipped, compile_failures, error): the rc2 class - a kernel entry point a
    build's sources reference that the build's source set does not define.  gaps is a list of (name, backend,
    header, caller, caller_line, n); caller_line is None when the referencing source's call site is not one the
    textual scan sees.  skipped and compile_failures are (path, detail) lists - the Mac world's compile verdicts,
    named as phase 1 names them.  error is a string when the check's own parse failed (a source set that moved):
    a fail, never a silent pass."""
    qfn = repo / "engines" / "qfn"
    decl_dir = qfn / "include" / "saguaro_qfn" / "kernels"
    if not decl_dir.is_dir():
        return [], 0, 0, [], [], f"{decl_dir.relative_to(repo)} is not in the tree - the declared set moved"
    src_root, metal_root = qfn / "src", qfn / "metal" / "src"
    if not src_root.is_dir() or not metal_root.is_dir():
        return [], 0, 0, [], [], "engines/qfn/src or engines/qfn/metal/src is not in the tree"
    try:
        host = host_sources_full(repo)
    except SystemExit as e:
        return [], 0, 0, [], [], str(e)
    generate = src_root / "program" / "generate.cpp"
    if not generate.exists():
        return [], 0, 0, [], [], f"{generate.relative_to(repo)} is not in the tree - the Metal build's strata " \
                         "executable source moved"
    # main()'s load half (qfn-host unit 1): compiled into the same executable, outside engines/qfn
    load_half = [p for p in [repo / "models" / "qfn" / "qfn_engine.cpp"] if p.exists()]
    src_files = tree_files(src_root, SOURCE_EXTS) + load_half
    metal_files = tree_files(metal_root, SOURCE_EXTS)
    header_files = tree_files(qfn / "include" / "saguaro_qfn", HEADER_EXTS)
    all_files = sorted(set(src_files) | set(metal_files) | set(header_files))
    # a name the tree #defines is a macro's, not a free function's: its calls expand to something else
    macros = set()
    for p in all_files:
        macros.update(DEFINE_RE.findall(p.read_text(encoding="utf-8", errors="replace")))
    declared, leaf_paths = {}, {}
    for p in sorted(decl_dir.glob("*.hpp")):
        text = p.read_text(encoding="utf-8", errors="replace")
        starts, directives = line_index(text)
        for name, (off, inline, path) in scan_text(strip_cpp(text), starts, directives, None).items():
            if name in macros:
                continue
            leaf_paths.setdefault(name, set()).add(path)
            prev = declared.get(name)
            if prev is None or (inline and not prev[2]):
                declared[name] = (p, off, inline, path)
    candidates = set(declared)
    ambiguous = {name for name, paths in leaf_paths.items() if len(paths) > 1}
    # every namespace path a leaf is declared in resolves to the leaf: the nm side's qualified match tells the
    # ambiguous leaves apart (block_bytes in dp4a and in sm75mma are one name to the textual side, two symbols)
    declared_paths = {(f"{path}::{name}" if path else name): name
                      for name, paths in leaf_paths.items() for path in paths}
    scans = {}
    for p in all_files:
        text = p.read_text(encoding="utf-8", errors="replace")
        starts, directives = line_index(text)
        occ = scan_text(strip_cpp(text), starts, directives, candidates)
        if occ:
            scans[p] = occ
    host_set = set(host)
    inline_defs = {name for p in header_files for name, rec in scans.get(p, {}).items() if rec["defs"]}
    metal_defs = set(inline_defs)
    for p in set(metal_files) | host_set | {generate} | set(load_half):
        metal_defs |= {name for name, rec in scans.get(p, {}).items() if rec["defs"]}
    cuda_defs = set(inline_defs)
    for p in src_files:
        cuda_defs |= {name for name, rec in scans.get(p, {}).items() if rec["defs"]}

    # the Metal side's caller set: the undefined strata::kernels symbols of the host sources compiled in the
    # Mac's world at -O2 - what the Mac's link sees, dead code and folded calls already gone
    referenced, skipped, compile_failures = {}, [], []
    if cc is not None:
        ggml = ggml_dir(repo, ggml_arg)
        own = work is None                                 # (called alone: a work folder of its own, removed after)
        if own:
            work = new_work(repo)
        try:
            stubs = stub_include_dir(repo, work)
            out_dir = work / "defs"
            out_dir.mkdir(parents=True, exist_ok=True)
            base = {"cc": cc, "stubs": stubs, "repo": repo}
            metal_sources = list(host) + ([generate] if generate not in host_set else []) + load_half
            jobs = [(p, str(out_dir), base, ggml) for p in metal_sources]
            mangled = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as ex:
                for path, status, detail in ex.map(compile_metal_one, jobs):
                    if status == "ok":
                        for sym in undef_kernel_symbols(Path(detail)):
                            mangled.setdefault(sym, set()).add(path)
                    elif status == "skip":
                        skipped.append((path, detail))
                    else:
                        compile_failures.append((path, detail))
        finally:
            if own:
                shutil.rmtree(work, ignore_errors=True)
        dem = demangle_map(set(mangled))
        for sym, srcs in sorted(mangled.items()):
            name = resolve_kernel_symbol(dem.get(sym, sym), declared_paths, candidates, ambiguous)
            if name is None:
                continue
            for s in sorted(srcs):
                referenced.setdefault(name, []).append((s, dem.get(sym, sym)))

    # the CUDA/HIP side's caller set: textual - the CUDA and HIP toolkits are not here to compile with
    cuda_callers = {p for p in src_files if p.suffix in COMPILED_EXTS}
    called_cuda = {}
    for p in cuda_callers:
        for name, rec in scans.get(p, {}).items():
            if rec["calls"]:
                called_cuda.setdefault(name, []).append((p, rec["calls"][0], len(rec["calls"])))
    n_referenced = len((set(referenced) | set(called_cuda)) & candidates)
    gaps = []
    for name in sorted(candidates):
        hdr = declared[name][0].relative_to(repo)
        if name in referenced and name not in metal_defs:
            src, _sig = referenced[name][0]
            line = None
            rec = scans.get(src, {}).get(name)
            if rec and rec["calls"]:
                line = rec["calls"][0]
            gaps.append((name, "Metal", hdr, src.relative_to(repo), line, len(referenced[name])))
        if name in called_cuda and name not in cuda_defs:
            caller, line, n = called_cuda[name][0]
            gaps.append((name, "CUDA/HIP", hdr, caller.relative_to(repo), line, n))
    return gaps, len(declared), n_referenced, skipped, compile_failures, None


def backend_definitions_phase(repo: Path, cc: str | None, ggml_arg: str | None, work: Path | None = None) -> int:
    gaps, n_declared, n_referenced, skipped, compile_failures, error = backend_definition_gaps(repo, cc, ggml_arg,
                                                                                               work)
    if error:
        print(f"FAIL backend definitions: {error}")
        return 1
    for path, detail in compile_failures:
        print(f"FAIL {path.relative_to(repo)}: {detail}")
    for path, detail in skipped:
        print(f"SKIP {path.relative_to(repo)}: {detail}")
    if cc is None:
        print("SKIP the Metal side of the backend definitions: no C++ compiler on this box - the host objects "
              "whose undefined symbols are the Mac link's reference set were not built (the CUDA/HIP side, "
              "textual, is still checked)")
    for name, backend, hdr, caller, line, n in gaps:
        why = ("the Mac build would fail to link (1.3.11-rc2's break)" if backend == "Metal"
               else "the CUDA/HIP build would fail to link")
        where = f"{caller}:{line}" if line else str(caller)
        units = "object" if backend == "Metal" else "site"
        print(f"FAIL {name}: declared in {hdr}, referenced from {where} ({n} {units}{'' if n == 1 else 's'}), "
              f"but no {backend} source defines it - {why}")
    print(f"check_non_linux: backend definitions: {n_declared} entry point(s) declared in "
          f"saguaro_qfn/kernels/*.hpp, {n_referenced} called by the sources the builds compile"
          + (", all defined in every backend (CUDA, HIP, Metal)" if not gaps and not compile_failures
             else f", {len(gaps) + len(compile_failures)} FAILED"))
    return 1 if gaps or compile_failures else 0


# ---- phase 3: the stub set's syntax (1.4.0-beta.11's Gemm::native break) ------------------------------------------
# The module docstring's phase 3.  The kernel library's sources - the src/engine/*.cpp GLOB the Mac build's
# strata_metal_kernels library compiles - define the shared classes' out-of-line members; a declaration that moves
# without its stub is silent on Linux (nothing here compiles the stub file) and breaks the Mac's compile there.
# Each source is compiled with -fsyntax-only against the shared headers under the metal_compat shim, in the
# Mac's world (-U__linux__, the same defines as the phases above): a member stub that drifted fails here as the
# compiler fails it on the Mac ("no declaration matches").  The verdicts follow phase 2's: a missing header is a
# named SKIP, a source that compiles only as it lands a named SKIP, a source that fails in both worlds a FAIL.
# No Apple toolchain, no GPU: the syntax check gaps.

GENERATED_MARK = "GENERATED by"
GENERATOR_NOTE = ("the file is GENERATED by metal/tools/gen_stubs.py: the headers moved after the last "
                  "regeneration - regenerate it on the Mac (the generator reads the failed link's undefined "
                  "symbols and clang++'s AST, neither on this box) or, as b4964f326 did, bring the stale line "
                  "in step with the header by hand")


def engine_stub_sources(repo: Path) -> list:
    """The Metal build's kernel-library sources: the src/engine/*.cpp GLOB of engines/qfn/cmake/backend_metal.cmake
    (strata_metal_kernels) - stubs.cpp, generated from the Mac's failed link, and the hand-written stub files
    beside it: the out-of-line definitions of the shared classes' members the Mac's link resolves.  The GLOB is
    flat (*.cpp over the one directory), so the directory's listing is the set; a source added there is checked
    without touching this file."""
    d = repo / "engines" / "qfn" / "metal" / "src" / "engine"
    if not d.is_dir():
        raise SystemExit(f"check_non_linux: {d.relative_to(repo)} is not in the tree - the Metal stub set "
                         "moved; update this check to follow it")
    return sorted(d.glob("*.cpp"))


def engine_includes(path: Path, base: dict, ggml: Path | None) -> list:
    """The kernel library's own include paths: phase 1's host set (metal_compat's stubs first, as the Metal build
    puts them) plus the strata_metal_kernels target's three of its own - metal/src (the engine's headers),
    runtime/mem (platform/mac_facts.hpp, MU-5's move) and the artifact reader's include (model_file.hpp's
    saguaro/artifact/gguf_source.hpp)."""
    qfn = base["repo"] / "engines" / "qfn"
    repo = base["repo"]
    return host_includes(path, base, ggml) + [
        f"-I{qfn / 'metal' / 'src'}",
        f"-I{repo / 'runtime' / 'mem'}",
        f"-I{repo / 'runtime' / 'artifact' / 'include'}",
    ]


# macOS's own constants (<sys/fcntl.h>, <sys/mman.h> Darwin values) this box's libc lacks: the stub world defines
# them so stream.cpp's Mac-only fcntl / mincore calls are checked, not failed.
MAC_SDK_CONSTS = ["-DF_RDAHEAD=45", "-DF_NOCACHE=48", "-DMINCORE_INCORE=1"]
# Darwin's libc spells mincore's vector char* (glibc: unsigned char*): an error line that is only that is this
# box's libc, not the tree - a source whose every error is one of these is checked otherwise and SKIPs.
DARWIN_LIBC = re.compile(r"invalid conversion from .char\*. to .unsigned char\*.")


def check_engine_stub_one(args) -> tuple:
    """(path, status, detail): status ok / fail / skip as check_one's.  A failure of the check's own machinery
    is this source's fail, never the run's."""
    try:
        return _check_engine_stub_one(args)
    except SystemExit as e:
        return args[0], "fail", str(e)
    except Exception as e:  # noqa: BLE001 - a vanished source is that source's verdict
        return args[0], "fail", f"the check itself failed: {e}"


def _check_engine_stub_one(args) -> tuple:
    path, base, ggml = args
    if GGML_INCLUDE.search(path.read_bytes()) and ggml is None:
        return path, "skip", "includes ggml.h and no llama.cpp checkout was found (--ggml-dir, " \
                             "$SAGUARO_GGML_DIR, third_party/llama.cpp)"
    inc = engine_includes(path, base, ggml)
    defines = ["-DSAGUARO_NATIVE_EXPERTS=1", "-DSAGUARO_GPU_METAL=1", "-DSTRATA_VERSION=\"0-check\"", *MAC_SDK_CONSTS]
    cmd = [base["cc"], "-std=c++20", "-fsyntax-only", *defines, *inc, "-U__linux__", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode == 0:
        return path, "ok", ""
    first = "\n  ".join([ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][:6])
    if re.search(r"fatal error:.*No such file or directory", p.stdout + p.stderr):
        # a header only another system provides (<sys/sysctl.h>, <mach-o/dyld.h> on a Mac): this box's limit,
        # named as the ggml ones are, not a break of the tree - the qfn-metal CI job compiles it with the real SDK
        return path, "skip", ("includes a header this box does not have (the Mac's SDK provides it; the "
                              "qfn-metal CI job compiles it with the real SDK):\n  " + first)
    # a name or a type this box's world cannot place: retry as it lands, as phase 2 does - the same flags with
    # __linux__ in.  A source that compiles there is fine in the worlds that exist, and this box's
    # Mac-approximation world (no __linux__, and no __APPLE__ either) leaves a platform header's branches empty
    cmd2 = [base["cc"], "-std=c++20", "-fsyntax-only", *defines, *inc, str(path)]
    p2 = subprocess.run(cmd2, capture_output=True, text=True)
    if p2.returncode == 0:
        return path, "skip", ("compiles as it lands but not in this box's Mac-approximation world: a platform "
                              "header declares nothing for it there; its Mac-world syntax is not checked here - "
                              "the qfn-metal CI job compiles it with the real SDK:\n  " + first)
    errs = [ln for ln in (p.stdout + p.stderr).splitlines() if " error: " in ln]
    if errs and all(DARWIN_LIBC.search(ln) and "mincore" in (p.stdout + p.stderr) for ln in errs):
        return path, "skip", ("compiles in the Mac's world except Darwin libc spellings this box's libc does not "
                              "share (mincore's char* vector) - the rest of it is checked; the qfn-metal CI job "
                              "compiles it with the real SDK:\n  " + first)
    detail = ("the Mac's world does not compile it, nor the as-landed world under the check's headers - a "
              "declaration/definition mismatch (beta.11's Gemm::native shape) breaks the Mac's build at the "
              "compile where this check caught it:\n  " + first)
    if GENERATED_MARK in path.read_text(encoding="utf-8", errors="replace")[:2000]:
        detail += "\n  " + GENERATOR_NOTE
    return path, "fail", detail


def stub_syntax_phase(repo: Path, cc: str | None, ggml_arg: str | None, work: Path | None = None) -> int:
    """Phase 3 (the module docstring): the kernel library's sources compiled with -fsyntax-only against the
    shared headers in the Mac's world - the beta.11 Gemm::native class, a member stub whose declaration moved.
    Returns the exit code - 0 clean (or a SKIP), 1 a source that does not compile in either world."""
    if cc is None:
        print("check_non_linux: SKIP the stub syntax: no C++ compiler on this box (c++ / g++ / clang++) - the "
              "kernel library's sources were not compiled")
        return 0
    try:
        srcs = engine_stub_sources(repo)
    except SystemExit as e:
        print(f"FAIL stub syntax: {e}")
        return 1
    ggml = ggml_dir(repo, ggml_arg)
    own = work is None
    if own:
        work = new_work(repo)
    results = []
    try:
        stubs = stub_include_dir(repo, work)
        base = {"cc": cc, "stubs": stubs, "repo": repo}
        jobs = [(p, base, ggml) for p in srcs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as ex:
            for r in ex.map(check_engine_stub_one, jobs):
                results.append(r)
                path, status, detail = r
                if status != "ok":
                    print(f"{status.upper()} {path.relative_to(repo)}" + (f": {detail}" if detail else ""))
    finally:
        if own:
            shutil.rmtree(work, ignore_errors=True)
    failed = [r for r in results if r[1] == "fail"]
    skipped = [r for r in results if r[1] == "skip"]
    print(f"check_non_linux: stub syntax: {len(results) - len(skipped) - len(failed)} of {len(results)} source(s) "
          "compile against the shared headers in the Mac's world (-fsyntax-only, the metal_compat shim)"
          + (f", {len(skipped)} skipped" if skipped else "")
          + (f", {len(failed)} FAILED" if failed else ""))
    return 1 if failed else 0


def new_work(repo: Path) -> Path:
    """This run's own work folder: a fresh tempfile.mkdtemp under the tree's scratch/ (the caller removes it)."""
    scratch = repo / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="check-non-linux-", dir=scratch))


def compile_phase(repo: Path, cc: str, ggml_arg: str | None, work: Path | None = None) -> int:
    """Phase 1 (the module docstring): the Mac build's host sources compiled in both worlds, their strata::
    symbols compared.  Returns the exit code - 0 clean, 1 a mismatch or a stub that broke."""
    ggml = ggml_dir(repo, ggml_arg)
    srcs = host_sources(repo)
    own = work is None
    if own:
        work = new_work(repo)
    results = []
    try:
        stubs = stub_include_dir(repo, work)
        base = {"cc": cc, "stubs": stubs, "repo": repo}
        jobs = [(p, str(work), base, ggml) for p in srcs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as ex:
            for r in ex.map(check_one, jobs):
                results.append(r)
                path, status, detail = r
                if status != "ok":
                    print(f"{status.upper()} {path.relative_to(repo)}" + (f": {detail}" if detail else ""))
    finally:
        if own:
            shutil.rmtree(work, ignore_errors=True)
    failed = [r for r in results if r[1] == "fail"]
    skipped = [r for r in results if r[1] == "skip"]
    print(f"check_non_linux: {len(results) - len(skipped) - len(failed)} of {len(results)} source(s) checked "
          f"(the Linux and non-Linux worlds compile and define the same strata:: symbols)"
          + (f", {len(skipped)} skipped" if skipped else "")
          + (f", {len(failed)} FAILED" if failed else ""))
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", help="the repository (default: this script's parent tree)")
    ap.add_argument("--ggml-dir", default=None, help="a llama.cpp checkout for the ggml headers "
                                                     "(default: $SAGUARO_GGML_DIR, then third_party/llama.cpp)")
    ap.add_argument("--defs-only", action="store_true",
                    help="run only the backend-definitions phase (its Metal side needs a C++ compiler; its "
                         "declared set, definitions and the CUDA/HIP side need none)")
    a = ap.parse_args(argv)
    repo = find_repo(a.repo)
    cc = compiler()
    rc = 0
    work = new_work(repo)
    try:
        if not a.defs_only:
            if cc is None:
                print("check_non_linux: SKIP - no C++ compiler (c++ / g++ / clang++) on this box "
                      "(the backend-definitions phase runs either way)")
            else:
                rc |= compile_phase(repo, cc, a.ggml_dir, work)
                rc |= stub_syntax_phase(repo, cc, a.ggml_dir, work)
        rc |= backend_definitions_phase(repo, cc, a.ggml_dir, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())