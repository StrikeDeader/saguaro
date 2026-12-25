#!/usr/bin/env python3
"""tools/build.py <build dir> [options] - ONE build entry point for every backend and every build (U4).

The recipe is the setup's own: this calls saguaro.py's compile_engine / compile_engine_hip /
compile_engine_metal_qfn (and compile_vision_qfn for --vision) with the build dir patched in, so a dev build
writes the same configure lines the setup writes - the top-level CMake with -DSAGUARO_QFN=ON for CUDA and HIP
(engines/qfn joins it as its add_subdirectory sub-build since P1.3 - it used to be an ExternalProject - with
the measured T4 options: the MMQ-tab types, the KQ-tab types, the tests, the kq libraries, the ISA floor),
engines/qfn's one CMake with -DSAGUARO_BACKEND=metal on a Mac (MU-8; metal/'s own project went with it) - and
nothing here is a
second recipe to keep in step.  tools/qfn/build.sh is a thin wrapper over this (its --cuda / --arch / VISION=1
CLI kept).  Users still build with ./saguaro.sh --setup (docs/SETUP.md); this is for building a candidate
engine without setting a model up.

    python tools/build.py scratch/build-t4                      CUDA, sm_75 (the measured T4 pair)
    python tools/build.py scratch/build-p40 --arch 61           Pascal: needs a CUDA 12.x toolkit (--nvcc ...);
                                                                CUDA 13 is refused up front with the reason
                                                                (saguaro.cuda_arch_refusal, as the setup's --nvcc)
    python tools/build.py scratch/build-amd --backend hip       ROCm's clang for gfx1201 (--arch gfx1201,gfx1100)
    python tools/build.py scratch/build-mac --backend metal     engines/qfn with -DSAGUARO_BACKEND=metal
                                                                (MU-8: metal/'s own project went with it;
                                                                the setup's Metal path)
    --vision                                                     the picture reader too (<dir>-vision/bin/vision-qfn),
                                                                as the setup's step 7 (CUDA and HIP)
    --print                                                      the configure and build lines each part gets,
                                                                without running anything (no compiler, no GPU)

Output: <dir>/qfn/saguaro-qfn, Qwen3.8-Flash-Next and Qwen4-35B-A3B in one binary (+ libsaguaro_kq.so,
libsaguaro_kq_tab.so on CUDA; the Metal engine lands in <dir>/qfn as well), the stamp in <dir>/QFN-BUILD.json -
the live build/'s stamp is never touched."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402  the setup's own build functions (nothing runs on import)
from setup import fail, say, get_llama_cpp  # noqa: E402  (the getter fetches llama.cpp at the pin: issue #3)

DEFAULT_ARCH = {"cuda": "75", "hip": "gfx1201", "metal": ""}
_SRC = None                                                # the engine source hash, once per run (it reads the tree)


class Printed(Exception):
    """--print: the lines were shown; stop before anything runs."""


def show_steps(conf, build_cmd, env, bat_name, **kw) -> None:
    """cmake_steps' place for --print: the configure and the build line as they would run, then stop."""
    say("  configure:")
    say("    " + SG.shell_join(conf))
    if kw.get("clean"):
        say("  clean:")
        say("    " + SG.shell_join(kw["clean"]))
    say("  build:")
    say("    " + SG.shell_join(build_cmd))
    raise Printed()


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="tools/build.py",
        description="one build entry point for every backend: the setup's own configure lines into <build dir> "
                    "(no model, no dashboard - the engine and, with --vision, the picture reader; a fresh clone's "
                    "llama.cpp it fetches at the pin itself, issue #3)")
    ap.add_argument("build_dir", metavar="<build dir>", help="where to build (a dev folder, e.g. scratch/build-t4;"
                    " reconfigured as it is - cmake keeps its cache)")
    ap.add_argument("--backend", choices=("cuda", "hip", "metal"), default="cuda",
                    help="cuda (NVIDIA, default), hip (AMD/ROCm) or metal (Apple Silicon)")
    ap.add_argument("--arch", help="the architectures: CUDA compute capabilities (75; 61,70 for Pascal / Volta -"
                    " a CUDA 12.x toolkit then) or HIP's (gfx1201,gfx1100); default " +
                    ", ".join(f"{k} {v or '-'}" for k, v in DEFAULT_ARCH.items()))
    ap.add_argument("--nvcc", help="the CUDA toolkit's nvcc (default: the newest installed toolkit that builds "
                    "for these archs, probed as the setup probes; CUDA 13 with sm_6x/sm_70 is refused)")
    ap.add_argument("--host-compiler", help="the C++ compiler nvcc uses, e.g. g++-12 (as the setup's switch)")
    ap.add_argument("--isa-floor", choices=("auto", "avx", "none"), default="auto",
                    help="engines/qfn's CPU instruction floor (auto: the setup's probe - avx on an AVX1-only CPU)")
    ap.add_argument("--rocm", help="the ROCm installation for --backend hip (default $ROCM_PATH or /opt/rocm)")
    ap.add_argument("--llama-dir", help="the llama.cpp checkout at the pin (default third_party/llama.cpp, "
                    "fetched at the pin itself when a fresh clone has none)")
    ap.add_argument("--gpu", help="the GPU numbers for the build's environment (CUDA_VISIBLE_DEVICES; default 0)")
    ap.add_argument("--vision", action="store_true",
                    help="also build the picture reader (<dir>-vision/bin/vision-qfn), as the setup's step 7 does")
    ap.add_argument("--print", action="store_true", dest="show",
                    help="show the configure and build lines and exit - nothing runs, no compiler, no GPU")
    return ap.parse_args(argv)


def arch_list(a) -> list:
    """--arch's list for this backend: numbers for CUDA (the compute capabilities), names for HIP."""
    given = (a.arch or "").replace(" ", "")
    what = "CUDA compute capabilities (61, 70, 75; bare numbers)" if a.backend == "cuda" else \
        "HIP architectures (gfx1201, gfx1100)"
    try:
        if given:
            return [int(x) for x in given.split(",")] if a.backend == "cuda" else given.split(",")
        d = DEFAULT_ARCH[a.backend]
        return [int(x) for x in d.split(",")] if d and a.backend == "cuda" else (d.split(",") if d else [])
    except ValueError:
        fail(f"--arch: '{a.arch}' is not a list of {what}")


def build_dir_of(a) -> Path:
    """<build dir> as given - and never the setup's build/: that one is the setup's, with its stamp and its
    engine (select_build_backend moves BUILD to build-hip / build-metal / build-sycl; all four are out of a dev
    tool's reach - compared against the folders' names, not BUILD, which this tool itself reassigns)."""
    bdir = Path(a.build_dir)
    for live in (SG.ROOT / "build", SG.ROOT / "build-hip", SG.ROOT / "build-metal", SG.ROOT / "build-sycl"):
        try:
            if bdir.resolve() == live.resolve():
                fail(f"{bdir} is one of the setup's build folders - the setup owns it (its stamp, its engine); "
                     "pick a dev folder (e.g. scratch/build-t4), or rebuild with ./saguaro.sh --setup --rebuild")
        except OSError:
            pass
    return bdir


def llama_dir(a) -> Path:
    """The llama.cpp checkout the build uses (the pin of both trees): --llama-dir's, or third_party/llama.cpp -
    which a fresh clone has none of yet, so the setup's own getter fetches it at the pinned commit (issue #3: the
    old build.sh stopped there and named QFN_GGML_DIR instead)."""
    if a.llama_dir:
        llama = Path(a.llama_dir)
        if not a.show and not (llama / "ggml" / "CMakeLists.txt").exists():
            fail(f"no llama.cpp checkout at {llama} (--llama-dir names a folder with ggml/CMakeLists.txt in it)")
        return llama
    llama = ROOT / "third_party" / "llama.cpp"
    if a.show:
        return llama                                  # (--print: the lines are all there is, nothing downloads)
    if not (llama / "ggml" / "CMakeLists.txt").exists():
        say(f"  no llama.cpp checkout at {llama} - fetching it at the pin (the setup's own getter)")
        llama = get_llama_cpp()
    return llama


def tool(name: str):
    """A build tool, found as issue #3 asks: this repo's .venv first (the setup's step 3 pip-installs cmake and
    ninja there - a fresh clone's tester reached for that .venv/bin by hand), then the running Python's own
    environment (saguaro.venv_tool's, the wrapper's .venv python included), then PATH."""
    for d in (ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin"), Path(sys.executable).parent):
        p = d / (name + (".exe" if os.name == "nt" else ""))
        if p.exists():
            return str(p)
    return shutil.which(name)


def check_tools(a) -> None:
    """cmake and ninja before anything runs: a tool in neither the .venv nor PATH stops the build with the way
    to get it (the setup's step 3, or a package), instead of a cmake / ninja failure minutes in.  On Windows a
    CUDA build also needs clang-cl (ALL the engines' C++, D-021; cl alone fails on generate.cpp) - said here
    with the way to get it (Visual Studio's clang component or LLVM), before anything downloads; saguaro.py's
    compile_engine says the same at its own point."""
    missing = [t for t in ("cmake", "ninja") if tool(t) is None]
    if missing:
        fail("no " + " and no ".join(missing) + f" in {ROOT / '.venv' / ('Scripts' if os.name == 'nt' else 'bin')}"
             " or on PATH: the build needs them",
             "run ./saguaro.sh --setup once: it pip-installs cmake and ninja into .venv - or install them and "
             "run again")
    if SG.WIN and a.backend == "cuda" and SG.find_clang_cl() is None:
        fail("no clang-cl (Visual Studio's 'C++ Clang tools for Windows' component, LLVM's, or on PATH): a "
             "Windows CUDA build compiles the engines' C++ with clang-cl (D-021; MSVC's cl alone does not "
             "compile engines/qfn's generate.cpp)", SG.VS_CLANG_GET)


def gpu_ids(a) -> list:
    return [int(x) for x in (a.gpu or "0").replace(" ", "").split(",")]


def src_of() -> str:
    global _SRC
    if _SRC is None:
        _SRC = SG.S.source_hash(SG.S.ENGINE_SOURCES)
    return _SRC


def resolve_cuda(a) -> tuple:
    """(nvcc, host compiler) for this build: --nvcc / --host-compiler as given, else the setup's probe
    (toolchain_for) - which refuses a CUDA 13 toolkit for Pascal / Volta up front, with the reason and where the
    12.x toolkit lives (cuda_arch_refusal), before any build folder or checkout is touched."""
    if a.nvcc and not (Path(a.nvcc).exists() or shutil.which(a.nvcc)):
        fail(f"no nvcc at {a.nvcc} (--nvcc takes a CUDA toolkit's bin/nvcc or its folder's nvcc; the default is "
             "the newest installed toolkit that builds for these archs)")
    nvcc, hc = SG.toolchain_for(arch_list(a), a.nvcc, a.host_compiler)
    if not nvcc:
        fail("no CUDA toolkit found that can build for these GPUs (" +
             ", ".join(f"sm_{x}" for x in arch_list(a)) + ")", SG.toolkit_hint(arch_list(a)))
    return nvcc, hc


def run_cuda(a, bdir: Path, llama: Path) -> dict | None:
    archs = arch_list(a)
    if a.show:
        nvcc, hc = a.nvcc or "nvcc", a.host_compiler          # (no probe in --print: nothing runs)
    else:
        nvcc, hc = a.toolchain                    # (resolved in main, before the llama.cpp guard: the Pascal /
                                                 #  Volta-on-CUDA-13 refusal comes first, as tools/qfn/build.sh's did)
    SG.BUILD, SG.STAMP = bdir, bdir / "QFN-BUILD.json"
    return SG.compile_engine(archs, gpu_ids(a), nvcc, hc, llama, src_of(), target=SG.QFN_TARGET,
                             isa_floor=None if a.isa_floor == "auto" else a.isa_floor)


def run_hip(a, bdir: Path, llama: Path) -> dict | None:
    archs = arch_list(a)
    root = Path(a.rocm or os.environ.get("ROCM_PATH") or "/opt/rocm")
    if not a.show and not (root / "llvm" / "bin" / "clang++").exists():
        fail(f"no ROCm at {root} (its llvm/bin/clang++): --rocm, or ROCm 7 installed (docs/AMD_SAGUARO.md)")
    pc = {"backend": "hip", "archs": archs, "rocm": str(root), "gpus": [{"index": i} for i in gpu_ids(a)]}
    SG.BUILD, SG.STAMP = bdir, bdir / "QFN-BUILD.json"
    return SG.compile_engine_hip(pc, llama, src_of(), target=SG.QFN_TARGET)


def run_metal(a, bdir: Path, llama: Path) -> dict | None:
    SG.BUILD, SG.STAMP = bdir, bdir / "QFN-BUILD.json"
    if a.show:
        SG.metal_cpp_step = lambda: ROOT / "third_party" / "metal-cpp"   # (no download in --print)
    return SG.compile_engine_metal_qfn(llama, src_of())


def run_vision(a, llama: Path, meta: dict | None) -> None:
    """The picture reader, as the setup's step 7: <dir>-vision/bin/vision-qfn (-hip on AMD), the engine's archs and
    toolkit.  Metal has no vision reader for QFN here (the setup's Mac path builds none)."""
    vdir = Path(str(a.build_dir).rstrip("/") + "-vision")
    SG.QFN_VBUILD, SG.QFN_VSTAMP = vdir, vdir / "QFN-BUILD.json"
    archs = (meta or {}).get("archs")
    if a.backend == "hip":
        pc = {"backend": "hip", "archs": archs or arch_list(a)}
    else:
        pc = {"backend": "cuda", "archs": archs or arch_list(a), "nvcc": (meta or {}).get("nvcc") or a.nvcc}
    if not SG.compile_vision_qfn(pc, meta or {"archs": pc["archs"]}, llama, src_of()):
        fail("the picture reader did not compile (the reason is above)")


def main(argv=None) -> int:
    a = parse(argv)
    if a.backend == "metal" and a.vision:
        say("  --vision: Metal has no picture reader for QFN here - skipped")
        a.vision = False
    bdir = build_dir_of(a)                  # (never the setup's build folders: first, before anything else)
    if a.backend == "cuda" and not a.show:
        a.toolchain = resolve_cuda(a)       # (the toolkit's refusal - CUDA 13 and Pascal / Volta - comes before
                                            #  the llama.cpp guard, as tools/qfn/build.sh's did)
    if not a.show:
        check_tools(a)                      # (cmake and ninja, the .venv's first - before anything downloads)
    llama = llama_dir(a)
    if a.show:
        SG.cmake_steps = show_steps          # (the lines, then Printed: nothing runs, no compiler, no GPU)
        SG.pick_cmake = lambda: "cmake"      # (--print on a PC without cmake: the lines are all there is)
    say(f"Saguaro engine build ({a.backend}) into {bdir}")
    engine = {"cuda": run_cuda, "hip": run_hip, "metal": run_metal}[a.backend]
    if a.show:
        fake = {"archs": arch_list(a), "nvcc": a.nvcc or "nvcc", "host_compiler": a.host_compiler}
        for part in [lambda: engine(a, bdir, llama)] + ([lambda: run_vision(a, llama, fake)] if a.vision else []):
            try:
                part()
            except Printed:
                pass
        return 0
    meta = engine(a, bdir, llama)
    if a.vision:
        run_vision(a, llama, meta)
    exe = SG.exe_for_target(SG.QFN_TARGET)
    if not exe.exists():
        fail(f"the build left no {exe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())