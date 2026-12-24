"""tools/test_setup_clangcl.py - the Windows compiler pick (D-021, made stock by p4-windows-clang-cl): clang-cl
compiles ALL the engines' C++ on Windows - found first in Visual Studio's 'C++ Clang tools for Windows' component
(vswhere -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang, then VC\\Tools\\Llvm\\x64\\bin\\clang-cl.exe),
then under LLVM's Program Files folder, then on PATH - and named as the C and C++ compiler of EVERY Windows
target's configure line (compile_engine, all families; the picture reader's line takes it too) - while nvcc's
host code stays Visual Studio's cl (no -DCMAKE_CUDA_HOST_COMPILER).  A Windows build without clang-cl stops
saying the exact steps for both sources (the component's and LLVM's winget line); check_pc reports the component
missing with its step even when standalone LLVM carries the build.  A CUDA toolkit CUDA_PATH points at (one
unpacked outside Program Files) is a candidate as given.  No GPU, no network, no Windows needed: WIN and the
probes are mocked (vswhere's output handed to the detection); Linux and Mac lines are asserted unchanged.  The
engines/qfn sub-build's compiler forwarding (REVIEW-RESULT F1) and the clang-cl feature-flag dedupe (N2) are
checked by running the real blocks from the two CMakeLists under `cmake -P`: CPU-only.

    python -m unittest tools.test_setup_clangcl -v
"""
from pathlib import Path
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import build as B  # noqa: E402


class ClangClFound(unittest.TestCase):
    """find_clang_cl: Visual Studio's clang component first (find_vs_clang_cl, mocked away here), then LLVM's
    folder under Program Files, then PATH, else None."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.program_files = self.root / "Program Files"
        self.program_files.mkdir()
        self.on_path = self.root / "some-bin" / "clang-cl"
        self.on_path.parent.mkdir()
        self.on_path.touch()

    def find(self, *, installed=True, on_path=True, vs_clang=None):
        if installed:
            llvm = self.program_files / "LLVM" / "bin"
            llvm.mkdir(parents=True)
            (llvm / "clang-cl.exe").touch()
        with patch.object(maya, "find_vs_clang_cl", return_value=vs_clang), \
                patch.dict(os.environ, {"ProgramW6432": str(self.program_files),
                                        "ProgramFiles": str(self.program_files)}), \
                patch.object(maya.shutil, "which", return_value=str(self.on_path) if on_path else None) as which:
            result = maya.find_clang_cl()
        return result, which

    def test_the_vs_component_copy_wins_over_everything(self):
        """D-021's order: the component's clang-cl (the one tied to the installed MSVC toolset) is the pick -
        neither LLVM's folder nor PATH is consulted for it."""
        vs = str(self.root / "VS" / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe")
        result, which = self.find(installed=True, on_path=True, vs_clang=vs)
        self.assertEqual(result, vs)
        which.assert_not_called()

    def test_program_files_copy_is_found_and_path_is_not_consulted(self):
        result, which = self.find()
        self.assertEqual(result, str(self.program_files / "LLVM" / "bin" / "clang-cl.exe"))
        which.assert_not_called()

    def test_path_is_the_fallback(self):
        result, which = self.find(installed=False)
        self.assertEqual(result, str(self.on_path))
        which.assert_called_once_with("clang-cl")

    def test_neither_says_none(self):
        result, which = self.find(installed=False, on_path=False)
        self.assertIsNone(result)
        which.assert_called_once_with("clang-cl")

    def test_wow64_python_still_finds_the_64_bit_llvm(self):
        """Review N1: under a 32-bit (WoW64) Python, ProgramFiles names 'Program Files (x86)' - the pick reads
        ProgramW6432 (the 64-bit one) first, so a 64-bit LLVM beside an (x86) ProgramFiles is still found."""
        x86 = self.root / "Program Files (x86)"
        x86.mkdir()
        llvm = self.program_files / "LLVM" / "bin"
        llvm.mkdir(parents=True)
        (llvm / "clang-cl.exe").touch()
        with patch.object(maya, "find_vs_clang_cl", return_value=None), \
                patch.dict(os.environ, {"ProgramW6432": str(self.program_files), "ProgramFiles": str(x86)}), \
                patch.object(maya.shutil, "which", return_value=None) as which:
            result = maya.find_clang_cl()
        self.assertEqual(result, str(self.program_files / "LLVM" / "bin" / "clang-cl.exe"))
        which.assert_not_called()

    def test_program_w6432_wins_over_program_files(self):
        """Both keys name a folder with an LLVM: the 64-bit one (ProgramW6432) is the pick, whatever the
        ProgramFiles of the moment says - a 32-bit Python's 'Program Files (x86)' copy is not the one built
        for."""
        for pf in (self.program_files, self.root / "Program Files (x86)"):
            llvm = pf / "LLVM" / "bin"
            llvm.mkdir(parents=True)
            (llvm / "clang-cl.exe").touch()
        with patch.object(maya, "find_vs_clang_cl", return_value=None), \
                patch.dict(os.environ, {"ProgramW6432": str(self.program_files),
                                        "ProgramFiles": str(self.root / "Program Files (x86)")}), \
                patch.object(maya.shutil, "which", return_value=None):
            self.assertEqual(maya.find_clang_cl(), str(self.program_files / "LLVM" / "bin" / "clang-cl.exe"))


class VsClangComponentDetection(unittest.TestCase):
    """find_vs_clang_cl - the plan's item 2 detection, its vswhere output mocked: the Visual Studio Installer's
    vswhere (a standalone one on PATH when that copy is missing - setup.find_vcvars's rule) asked with
    -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property installationPath, then
    VC\\Tools\\Llvm\\x64\\bin\\clang-cl.exe under the installation it names.  No Windows, no vswhere, no network."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pf86 = self.root / "Program Files (x86)"
        (self.pf86 / "Microsoft Visual Studio" / "Installer").mkdir(parents=True)
        self.vswhere = self.pf86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        self.vswhere.touch()
        self.install = self.root / "VS" / "2022" / "BuildTools"
        self.clang_cl = self.install / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"

    def detect(self, *, installer_vswhere=True, path_vswhere=False, out=""):
        env = {"ProgramFiles(x86)": str(self.pf86) if installer_vswhere else str(self.root / "no-vswhere-here")}
        with patch.dict(os.environ, env, clear=False), \
                patch.object(maya.shutil, "which", return_value=str(self.vswhere) if path_vswhere else None), \
                patch.object(maya.S, "out", return_value=out) as run:
            result = maya.find_vs_clang_cl()
        return result, run

    def test_the_component_query_is_the_plan_s_own(self):
        """vswhere is asked with -requires Microsoft.VisualStudio.Component.VC.Llvm.Clang -property
        installationPath, latest and prerelease instances included, as find_vcvars asks for the toolset."""
        _, run = self.detect(out=str(self.install))
        asked = run.call_args[0][0]
        self.assertEqual(asked[:1], [str(self.vswhere)])
        self.assertEqual(asked[1:], ["-latest", "-prerelease", "-products", "*", "-requires",
                                     "Microsoft.VisualStudio.Component.VC.Llvm.Clang", "-property",
                                     "installationPath"])

    def test_the_component_s_clang_cl_is_returned_when_the_file_is_there(self):
        self.clang_cl.parent.mkdir(parents=True)
        self.clang_cl.touch()
        result, _ = self.detect(out=str(self.install) + "\n")
        self.assertEqual(result, str(self.clang_cl))

    def test_no_instance_with_the_component_says_none(self):
        """vswhere answers nothing (no install carries the component): None - find_clang_cl falls through to
        LLVM and PATH, and check_pc says how to add the component."""
        result, _ = self.detect(out="")
        self.assertIsNone(result)

    def test_an_installation_without_the_file_says_none(self):
        self.assertFalse(self.clang_cl.exists())
        result, _ = self.detect(out=str(self.install))
        self.assertIsNone(result)

    def test_no_vswhere_anywhere_says_none_without_asking(self):
        result, run = self.detect(installer_vswhere=False, path_vswhere=False)
        self.assertIsNone(result)
        run.assert_not_called()

    def test_a_standalone_vswhere_on_path_is_used(self):
        self.clang_cl.parent.mkdir(parents=True)
        self.clang_cl.touch()
        result, run = self.detect(installer_vswhere=False, path_vswhere=True, out=str(self.install))
        self.assertEqual(result, str(self.clang_cl))
        self.assertEqual(run.call_args[0][0][0], str(self.vswhere))


class WindowsQfnLine(unittest.TestCase):
    """compile_engine's configure line on Windows: every target takes clang-cl for C and C++ (D-021: all the
    engines' C++), CUDA's host stays cl; every non-Windows build is the line it was."""

    def line(self, *, win, target, clang_cl="C:\\LLVM\\bin\\clang-cl.exe", host_compiler=None):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build_dir, stamp = root / "build", root / "build" / "MAYA-BUILD.json"
            build_dir.mkdir()
            got = []

            def fake_steps(conf, build_cmd, env, bat, nvcc=None):
                got.append(conf)
                return None

            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", win), \
                        patch.object(maya, "BUILD", build_dir), patch.object(maya, "STAMP", stamp), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "cached_generator", return_value=None), \
                        patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "cuda_lib_dirs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya.shutil, "which", return_value=None), \
                        patch.object(maya, "find_clang_cl", return_value=clang_cl) as find, \
                        patch.object(maya, "cmake_steps", side_effect=fake_steps):
                    maya.compile_engine([75], [0], "C:\\CUDA\\bin\\nvcc.exe", host_compiler, root / "llama",
                                        "src-sha", target=target)
            finally:
                for q_ in quiet:
                    q_.stop()
        return got[0], find

    def test_the_windows_qfn_line_names_clang_cl_for_c_and_cxx(self):
        conf, find = self.line(win=True, target=maya.QFN_TARGET)
        self.assertIn("-DCMAKE_C_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CXX_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:\\CUDA\\bin\\nvcc.exe", conf)
        self.assertNotIn("-DCMAKE_CUDA_HOST_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        find.assert_called_once()

    def test_cuda_s_host_code_stays_cl_on_windows(self):
        """nvcc's host compiler is not named at all (no --host-compiler on Windows): cl in the vcvars64
        environment takes it - the 12-08 build's split (C++ by clang-cl, CUDA's host by cl)."""
        conf, _ = self.line(win=True, target=maya.QFN_TARGET)
        self.assertFalse([c for c in conf if c.startswith("-DCMAKE_CUDA_HOST_COMPILER")], conf)

    def test_every_other_windows_target_takes_clang_cl_too(self):
        """D-021: ALL the engines' C++ on Windows is clang-cl's - the maya / maya-ds4 / maya-mm3 lines (every
        other target compile_engine builds) name it for C and C++ as the QFN line always did; the p1-windows-ci
        review's M-1 (these three kept on cl) is what closes it, with the top CMakeLists' clang-cl feature-flag
        block giving their CPU kernels what clang-cl checks intrinsics against."""
        for target in ("maya", "maya-ds4", "maya-mm3"):
            conf, find = self.line(win=True, target=target)
            self.assertIn("-DCMAKE_C_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
            self.assertIn("-DCMAKE_CXX_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
            self.assertFalse([c for c in conf if c.startswith("-DCMAKE_CUDA_HOST_COMPILER")], conf)
            find.assert_called_once()

    def test_linux_and_mac_lines_are_unchanged(self):
        conf, find = self.line(win=False, target=maya.QFN_TARGET)
        self.assertFalse([c for c in conf if c.endswith("clang-cl.exe")], conf)
        find.assert_not_called()
        conf, _ = self.line(win=False, target="maya", host_compiler="g++-12")
        self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=g++-12", conf)

    def test_a_windows_build_without_clang_cl_says_both_ways_to_get_it(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build_dir = root / "build"
            build_dir.mkdir()
            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", True), patch.object(maya, "BUILD", build_dir), \
                        patch.object(maya, "STAMP", build_dir / "MAYA-BUILD.json"), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "cached_generator", return_value=None), \
                        patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya, "find_clang_cl", return_value=None), \
                        patch.object(maya.S, "UI", None), patch("sys.stdout", new=out):
                    with self.assertRaises(SystemExit):
                        maya.compile_engine([75], [0], "C:\\CUDA\\bin\\nvcc.exe", None, root / "llama", "src-sha",
                                            target=maya.QFN_TARGET)
            finally:
                for q_ in quiet:
                    q_.stop()
        said = out.getvalue()
        self.assertIn("winget install -e --id LLVM.LLVM", said)                      # the LLVM way (LLVM_GET)
        self.assertIn("C++ Clang tools for Windows", said)                           # the component's step
        self.assertIn("Microsoft.VisualStudio.Component.VC.Llvm.Clang", said)


class QfnSubbuildForwarding(unittest.TestCase):
    """The engines/qfn sub-build is configured with the top build's compilers (REVIEW-RESULT F1): ExternalProject
    does not pass CMAKE_C_COMPILER / CMAKE_CXX_COMPILER down by itself - unnamed, the sub-build configures itself
    fresh in the vcvars64 environment and picks cl, and saguaro-qfn.exe fails on generate.cpp on any modern GPU.
    The top CMakeLists therefore names them for the qfn_engine ExternalProject under
    `if(WIN32 OR (_qfn_old AND NOT _qfn_new))`: Windows takes the setup's clang-cl on every arch list; elsewhere
    only the all-pre-Turing list, as before.  The checks run the real forwarding block from CMakeLists.txt under
    `cmake -P` - CPU-only, no CUDA, no GPU."""

    def branch(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        return text[text.index("if(SAGUARO_QFN AND MAYA_ENABLE_CUDA)"):
                    text.index("elseif(SAGUARO_QFN AND MAYA_ENABLE_HIP)")]

    def forwarding_block(self):
        branch = self.branch()
        m = re.search(r"if\(WIN32 OR \(_qfn_old AND NOT _qfn_new\)\)\n.*?endif\(\)", branch, re.S)
        self.assertIsNotNone(m, "CMakeLists.txt no longer forwards the C and C++ compilers to the qfn_engine "
                                "ExternalProject under `if(WIN32 OR (_qfn_old AND NOT _qfn_new))`: the engines/qfn "
                                "sub-build would self-detect cl on a modern GPU and saguaro-qfn.exe would fail on "
                                "generate.cpp again")
        return m.group(0)

    def flags(self, *, win, old, new):
        cmake = maya.shutil.which("cmake")
        if cmake is None:
            self.skipTest("no cmake on PATH")
        cc = "C:/LLVM/bin/clang-cl.exe"
        script = (f"set(CMAKE_C_COMPILER {cc})\n"
                  f"set(CMAKE_CXX_COMPILER {cc})\n"
                  f"set(WIN32 {'TRUE' if win else 'FALSE'})\n"
                  f"set(_qfn_old \"{old}\")\n"
                  f"set(_qfn_new {'ON' if new else 'OFF'})\n"
                  "set(_qfn_extra)\n"
                  f"{self.forwarding_block()}\n"
                  "foreach(_x IN LISTS _qfn_extra)\n"
                  '  message(STATUS "FLAG ${_x}")\n'
                  "endforeach()\n")
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "qfn_extra_forward.cmake"
            path.write_text(script, encoding="utf-8")
            r = subprocess.run([cmake, "-P", str(path)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return [ln.split("FLAG ", 1)[1] for ln in r.stdout.splitlines() if "FLAG " in ln]

    def test_the_block_is_outside_the_pascal_volta_branch_and_appends_once(self):
        branch = self.branch()
        block = self.forwarding_block()
        self.assertIn(block, branch)
        self.assertLess(branch.index("if(WIN32 OR"), branch.index("if(_qfn_old AND NOT _qfn_new)"),
                        "the compiler forwarding sits inside the Pascal / Volta branch again: a modern GPU "
                        "(Turing and newer) would not forward it to the sub-build")
        self.assertEqual(branch.count("-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"), 1)
        self.assertEqual(branch.count("-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"), 1)
        self.assertIn("${_qfn_extra}", branch)   # (and _qfn_extra still reaches CMAKE_ARGS)

    def test_windows_forwards_the_compilers_on_a_modern_gpu(self):
        """F1's case: a Turing-or-newer card (_qfn_new ON, no _qfn_old) - the sub-build must be named clang-cl,
        not self-detect cl."""
        self.assertEqual(self.flags(win=True, old="", new=True),
                         ["-DCMAKE_C_COMPILER=C:/LLVM/bin/clang-cl.exe",
                          "-DCMAKE_CXX_COMPILER=C:/LLVM/bin/clang-cl.exe"])

    def test_windows_all_pre_turing_list_forwards_too(self):
        """The case that worked before, through the branch's own append: the same flags now from the one block."""
        self.assertEqual(self.flags(win=True, old="61", new=False),
                         ["-DCMAKE_C_COMPILER=C:/LLVM/bin/clang-cl.exe",
                          "-DCMAKE_CXX_COMPILER=C:/LLVM/bin/clang-cl.exe"])

    def test_linux_all_pre_turing_still_forwards(self):
        self.assertEqual(self.flags(win=False, old="61", new=False),
                         ["-DCMAKE_C_COMPILER=C:/LLVM/bin/clang-cl.exe",
                          "-DCMAKE_CXX_COMPILER=C:/LLVM/bin/clang-cl.exe"])

    def test_linux_modern_still_self_detects(self):
        """Unchanged: off Windows with a modern arch list the sub-build keeps detecting its own compilers, as
        before this fix."""
        self.assertEqual(self.flags(win=False, old="", new=True), [])


class ClangFeatureFlagDedupe(unittest.TestCase):
    """The clang-cl feature-flag pass at the end of engines/qfn/CMakeLists.txt (REVIEW-RESULT N2): the P6 block
    above already names some /clang: flags for expert.cpp and q2_avx2.cpp, so the pass appends only the flags the
    file's options do not carry yet - the net set per file is the same, said once.  The check runs the real
    append loop from engines/qfn/CMakeLists.txt under `cmake -P`: CPU-only."""

    def append_loop(self):
        text = (ROOT / "engines" / "qfn" / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(r"set\(_add\).*?endforeach\(\)", text, re.S)
        self.assertIsNotNone(m, "engines/qfn/CMakeLists.txt no longer has the clang-cl feature-flag append loop "
                                "(set(_add) ... the foreach over it ... endforeach)")
        return m.group(0)

    def flags_for(self, options):
        cmake = maya.shutil.which("cmake")
        if cmake is None:
            self.skipTest("no cmake on PATH")
        # (the project's own minimum, so CMP0057 is NEW and IN_LIST is an operator, as in the real build)
        script = ("cmake_minimum_required(VERSION 3.24)\n"
                  f'set(_o "{options}")\n'
                  f"{self.append_loop()}\n"
                  "foreach(_x IN LISTS _o)\n"
                  '  message(STATUS "FLAG ${_x}")\n'
                  "endforeach()\n")
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "clang_flags.cmake"
            path.write_text(script, encoding="utf-8")
            r = subprocess.run([cmake, "-P", str(path)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return [ln.split("FLAG ", 1)[1] for ln in r.stdout.splitlines() if "FLAG " in ln]

    def test_expert_cpp_is_not_given_the_same_flags_twice(self):
        """The P6 clang-cl block already names vnni / vbmi / f16c / fma for expert.cpp: the pass adds the rest
        (f, bw, vl, dq, vpopcntdq, bmi2) and repeats nothing."""
        self.assertEqual(self.flags_for("/arch:AVX512;/clang:-mavx512vnni;/clang:-mavx512vbmi;/clang:-mf16c;"
                                        "/clang:-mfma"),
                         ["/arch:AVX512", "/clang:-mavx512vnni", "/clang:-mavx512vbmi", "/clang:-mf16c",
                          "/clang:-mfma", "/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl",
                          "/clang:-mavx512dq", "/clang:-mavx512vpopcntdq", "/clang:-mbmi2"])

    def test_q2_avx2_cpp_is_not_given_the_same_flags_twice(self):
        self.assertEqual(self.flags_for("/arch:AVX2;/clang:-mfma;/clang:-mf16c"),
                         ["/arch:AVX2", "/clang:-mfma", "/clang:-mf16c", "/clang:-mavx2"])

    def test_an_avx512_file_of_the_msvc_block_gets_the_whole_set(self):
        """iq_avx512.cpp and friends: the P6 MSVC block names only /arch:AVX512 - the pass adds every flag."""
        self.assertEqual(self.flags_for("/arch:AVX512"),
                         ["/arch:AVX512", "/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl",
                          "/clang:-mavx512dq", "/clang:-mavx512vnni", "/clang:-mavx512vbmi",
                          "/clang:-mavx512vpopcntdq", "/clang:-mbmi2", "/clang:-mf16c", "/clang:-mfma"])


class Win32ClangClSelection(unittest.TestCase):
    """The top CMakeLists' WIN32 branch picking clang-cl (PLAN-p4-windows-clang-cl item 4: a CMake script-mode
    test), run for real under `cmake -P` with the compiler variables mocked: the detection block (_maya_clang_cl),
    the /clang: feature-flag append loop over a file's options, and the glob's pattern; the MAYA_PORTABLE flag
    block is pinned by text - add_compile_options is not a scriptable command, so it cannot run under -P.
    CPU-only, no Windows, no compiler."""

    def tool(self):
        cmake = maya.shutil.which("cmake")
        if cmake is None:
            self.skipTest("no cmake on PATH")
        return cmake

    def run_script(self, script):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "clang_cl_selection.cmake"
            path.write_text(script, encoding="utf-8")
            r = subprocess.run([self.tool(), "-P", str(path)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def cmake_text(self):
        return (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

    def detection_block(self):
        text = self.cmake_text()
        start = text.index("set(_maya_clang_cl OFF)")
        msg = text.index('message(STATUS "Saguaro: the engines', start)
        end = text.index("\nendif()\n", msg) + len("\nendif()\n")
        block = text[start:end]
        self.assertIn("MATCHES \"clang-cl", block)
        return block

    def picked(self, *, win, compiler_id, compiler):
        script = ("cmake_minimum_required(VERSION 3.24)\n"
                  f"set(WIN32 {'TRUE' if win else 'FALSE'})\n"
                  f"set(CMAKE_CXX_COMPILER_ID {compiler_id})\n"
                  f"set(CMAKE_CXX_COMPILER \"{compiler}\")\n"
                  f"{self.detection_block()}\n"
                  'message(STATUS "PICK ${_maya_clang_cl}")\n')
        out = self.run_script(script)
        picks = [ln.split("PICK ", 1)[1] for ln in out.splitlines() if "PICK " in ln]
        self.assertEqual(len(picks), 1, out)
        return picks[0]

    def test_a_clang_cl_driver_is_picked(self):
        """What saguaro.py's compile_engine and the workflow pass: a Clang-ID compiler named clang-cl(.exe)."""
        self.assertEqual(self.picked(win=True, compiler_id="Clang", compiler="C:/LLVM/bin/clang-cl.exe"), "ON")
        self.assertEqual(self.picked(win=True, compiler_id="Clang", compiler="clang-cl"), "ON")

    def test_the_driver_name_is_case_folded(self):
        self.assertEqual(self.picked(win=True, compiler_id="Clang", compiler="C:/LLVM/BIN/CLANG-CL.EXE"), "ON")

    def test_a_plain_clang_driver_is_not_picked(self):
        """ROCm's clang.exe - the HIP build's compiler on Windows (D-021: hipcc's clang for HIP) - keeps its own
        path: no clang-cl in its name, so the detection stays off."""
        self.assertEqual(self.picked(win=True, compiler_id="Clang", compiler="C:/ROCm/bin/clang.exe"), "OFF")

    def test_cl_is_not_picked(self):
        self.assertEqual(self.picked(win=True, compiler_id="MSVC", compiler="C:/VS/VC/Tools/MSVC/cl.exe"), "OFF")

    def test_off_windows_the_detection_is_always_off(self):
        """The Linux invariant: whatever the compiler, _maya_clang_cl stays off (the Linux CMakeCache stays
        byte-for-byte the same - the before/after configure pair proves the cache half)."""
        self.assertEqual(self.picked(win=False, compiler_id="Clang", compiler="/usr/bin/clang-cl"), "OFF")
        self.assertEqual(self.picked(win=False, compiler_id="GNU", compiler="/usr/bin/g++"), "OFF")

    def append_loop(self):
        m = re.search(r"set\(_add\).*?endforeach\(\)", self.cmake_text(), re.S)
        self.assertIsNotNone(m, "CMakeLists.txt no longer has the clang-cl feature-flag append loop "
                                "(set(_add) ... the foreach over it ... endforeach)")
        return m.group(0)

    def flags_for(self, options):
        script = ("cmake_minimum_required(VERSION 3.24)\n"
                  f'set(_o "{options}")\n'
                  f"{self.append_loop()}\n"
                  "foreach(_x IN LISTS _o)\n"
                  '  message(STATUS "FLAG ${_x}")\n'
                  "endforeach()\n")
        out = self.run_script(script)
        return [ln.split("FLAG ", 1)[1] for ln in out.splitlines() if "FLAG " in ln]

    def test_an_avx512_kernel_gets_the_feature_set(self):
        """expert.cpp and the iq/kq AVX-512 rows: /arch:AVX512 alone leaves VNNI / VBMI / F16C / FMA off for
        clang-cl, so the ten-flag set rides with it."""
        self.assertEqual(self.flags_for("/arch:AVX512"),
                         ["/arch:AVX512", "/clang:-mavx512f", "/clang:-mavx512bw", "/clang:-mavx512vl",
                          "/clang:-mavx512dq", "/clang:-mavx512vnni", "/clang:-mavx512vbmi",
                          "/clang:-mavx512vpopcntdq", "/clang:-mbmi2", "/clang:-mf16c", "/clang:-mfma"])

    def test_a_flag_already_carried_is_not_repeated(self):
        self.assertEqual(self.flags_for("/arch:AVX512;/clang:-mavx512vnni;/clang:-mavx512vbmi"),
                         ["/arch:AVX512", "/clang:-mavx512vnni", "/clang:-mavx512vbmi", "/clang:-mavx512f",
                          "/clang:-mavx512bw", "/clang:-mavx512vl", "/clang:-mavx512dq",
                          "/clang:-mavx512vpopcntdq", "/clang:-mbmi2", "/clang:-mf16c", "/clang:-mfma"])

    def test_an_avx2_kernel_gets_its_three(self):
        self.assertEqual(self.flags_for("/arch:AVX2;/fp:strict"),
                         ["/arch:AVX2", "/fp:strict", "/clang:-mavx2", "/clang:-mfma", "/clang:-mf16c"])

    def test_a_plain_avx_kernel_gets_one(self):
        self.assertEqual(self.flags_for("/arch:AVX"), ["/arch:AVX", "/clang:-mavx"])

    def test_a_file_without_an_arch_level_is_left_alone(self):
        """The pool, the probe, exl3_cpu.cpp and the AVX1 rows (per-function target attributes): no /arch: in
        their options, nothing appended."""
        self.assertEqual(self.flags_for("-ffp-contract=off"), ["-ffp-contract=off"])

    def test_the_glob_covers_the_cpu_kernel_tree(self):
        """The block's glob line, run for real over the tree: it must name every kernel file the /arch: blocks
        above give options to (and nothing outside src/kernels/cpu)."""
        text = self.cmake_text()
        m = re.search(r'file\(GLOB _maya_cpu_kernel_files "([^"]+)"\)', text)
        self.assertIsNotNone(m, "CMakeLists.txt no longer globs _maya_cpu_kernel_files")
        pattern = m.group(1)
        self.assertEqual(pattern, "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/*.cpp")
        script = ("cmake_minimum_required(VERSION 3.24)\n"
                  f'file(GLOB _maya_cpu_kernel_files "{ROOT.as_posix()}/src/kernels/cpu/*.cpp")\n'
                  "foreach(_x IN LISTS _maya_cpu_kernel_files)\n"
                  '  message(STATUS "GLOB ${_x}")\n'
                  "endforeach()\n")
        out = self.run_script(script)
        found = {Path(ln.split("GLOB ", 1)[1]).name for ln in out.splitlines() if "GLOB " in ln}
        for want in ("expert.cpp", "q2_avx2.cpp", "iq_avx512.cpp", "iq_avx2.cpp", "kq_avx512.cpp",
                     "iq_avx512_one.cpp", "iq2v_rows.cpp", "iq3v_rows.cpp", "iq_avx1.cpp", "exl3_cpu.cpp"):
            self.assertIn(want, found)

    def test_the_portable_block_spells_the_flags(self):
        """MAYA_PORTABLE under clang-cl: the static runtime twice (/MT on the C and C++ objects and
        -Xcompiler=/MT on CUDA's host code - cl's whatever compiles the C++), Release's /O2, and the AVX2
        baseline under MAYA_CPU_X86.  Pinned by text: add_compile_options does not run under cmake -P."""
        text = self.cmake_text()
        start = text.index("if(MAYA_PORTABLE AND _maya_clang_cl)")
        end = text.index("endif()", text.index("/arch:AVX2>)", start))
        end = text.index("endif()", end + len("endif()")) + len("endif()")
        block = text[start:end]
        self.assertIn("$<$<OR:$<COMPILE_LANGUAGE:C>,$<COMPILE_LANGUAGE:CXX>>:/MT>", block)
        self.assertIn("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MT>", block)
        self.assertIn("$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2>", block)
        self.assertIn("$<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>", block)
        self.assertIn("if(MAYA_CPU_X86)", block)


class WindowsVisionLine(unittest.TestCase):
    """compile_vision_qfn's CUDA line on Windows takes clang-cl when it is there, and is the old line without
    it (the reader then falls back to cl as before)."""

    def line(self, *, win, clang_cl):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            vbuild = root / "build-vision-qfn"
            vbuild.mkdir()
            got = []

            def fake_steps(conf, build_cmd, env, bat, vcvars=None, nvcc=None, **kw):
                got.append(conf)
                return None

            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", win), \
                        patch.object(maya, "QFN_VBUILD", vbuild), \
                        patch.object(maya, "QFN_VSTAMP", vbuild / "QFN-BUILD.json"), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya.shutil, "which", return_value=None), \
                        patch.object(maya, "find_clang_cl", return_value=clang_cl), \
                        patch.object(maya, "cmake_steps", side_effect=fake_steps):
                    maya.compile_vision_qfn({"backend": "cuda", "nvcc": "C:\\CUDA\\bin\\nvcc.exe", "archs": [75]},
                                            {"archs": [75], "nvcc": "C:\\CUDA\\bin\\nvcc.exe", "host_compiler": None},
                                            root / "llama", "src-sha")
            finally:
                for q_ in quiet:
                    q_.stop()
        return got[0]

    def test_the_reader_takes_clang_cl_on_windows(self):
        conf = self.line(win=True, clang_cl="C:\\LLVM\\bin\\clang-cl.exe")
        self.assertIn("-DCMAKE_C_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CXX_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)

    def test_without_clang_cl_the_reader_line_is_as_before(self):
        conf = self.line(win=True, clang_cl=None)
        self.assertFalse([c for c in conf if c.endswith("clang-cl.exe")], conf)

    def test_linux_lines_are_unchanged(self):
        conf = self.line(win=False, clang_cl="C:\\LLVM\\bin\\clang-cl.exe")
        self.assertFalse([c for c in conf if c.endswith("clang-cl.exe")], conf)


class CudaPathToolkit(unittest.TestCase):
    """A toolkit CUDA_PATH points at - one unpacked outside Program Files - is a candidate as given: found, and
    the setup's pick takes it when it is the toolkit for these GPUs."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.toolkit = self.root / "cuda-13.5"
        (self.toolkit / "bin").mkdir(parents=True)
        (self.toolkit / "bin" / "nvcc.exe").touch()
        self.program_files = self.root / "Program Files"
        self.program_files.mkdir()

    def test_cuda_path_is_a_candidate_and_the_pick(self):
        with patch.object(maya, "WIN", True), \
                patch.dict(os.environ, {"CUDA_PATH": str(self.toolkit), "ProgramFiles": str(self.program_files)}), \
                patch.object(maya.shutil, "which", return_value=None), \
                patch.object(maya.S, "nvcc_version", lambda c: (13, 5)):
            cands = maya.nvcc_candidates()
            self.assertIn(str(self.toolkit / "bin" / "nvcc.exe"), cands)
            self.assertEqual(maya.find_nvcc([75]), (str(self.toolkit / "bin" / "nvcc.exe"), (13, 5)))

    def test_the_given_toolkit_is_used_whatever_its_folder(self):
        """toolkit_root_defs names CUDAToolkit_ROOT for it, so CMake cannot take cudart from another toolkit."""
        nvcc = str(self.toolkit / "bin" / "nvcc.exe")
        defs = maya.toolkit_root_defs(nvcc)
        self.assertEqual(defs, [f"-DCUDAToolkit_ROOT={self.toolkit}"])


class BuildPyCheckTools(unittest.TestCase):
    """tools/build.py's check_tools on Windows: a CUDA build stops without clang-cl saying the winget line, before
    anything downloads; with clang-cl (or off Windows) it passes."""

    def check(self, *, win, clang_cl, backend="cuda"):
        a = B.parse([str(self._dir), "--backend", backend])
        out = io.StringIO()
        with patch.object(B.SG, "WIN", win), patch.object(B.SG, "find_clang_cl", return_value=clang_cl), \
                patch.object(B, "tool", return_value="cmake"), patch.object(B.SG.S, "UI", None), \
                patch("sys.stdout", new=out):
            B.check_tools(a)
        return out.getvalue()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self._dir = str(Path(temp.name) / "build-t4")

    def test_a_windows_cuda_build_without_clang_cl_says_winget(self):
        with self.assertRaises(SystemExit):
            self.check(win=True, clang_cl=None)

    def test_with_clang_cl_the_tools_check_passes(self):
        self.assertEqual(self.check(win=True, clang_cl="C:\\LLVM\\bin\\clang-cl.exe"), "")

    def test_off_windows_no_clang_cl_is_asked_for(self):
        self.assertEqual(self.check(win=False, clang_cl=None), "")

    def test_a_hip_build_needs_no_clang_cl(self):
        self.assertEqual(self.check(win=True, clang_cl=None, backend="hip"), "")


class CheckFlowFamilyResolution(unittest.TestCase):
    """The --check flow's family dict includes QWEN4 (and LING, MM3 for completeness), so --check --model Qwen4
    resolves to "qwen4" and check_pc prints the clang-cl line for it."""

    def resolved_family(self, model):
        """(was a pin over saguaro.py's source; P1 item 7: it runs - the real main()'s --check flow with the PC
        check faked, so no card is probed: -> the family the flow resolved the model to.)"""
        seen = []

        def fake_check_pc(a, family="glm", gguf=False, ds4_quant="exl3"):
            seen.append(family)
            return {"backend": "cuda", "gpus": [{"index": 0, "name": "Tesla T4", "vram_gb": 16.0, "arch": "75"}]}

        with patch.object(sys, "argv", ["saguaro.py", "--check", "--model", model]), \
                patch.object(maya, "check_pc", fake_check_pc), \
                patch.dict(os.environ, {"SAGUARO_SH": "1"}), \
                patch.object(maya, "say", side_effect=lambda *a, **k: None):
            # (SAGUARO_SH: never re-exec through saguaro.sh under a system Python - the flow must run here)
            with patch("sys.stdout", new=io.StringIO()):
                self.assertEqual(maya.main(), 0)
        self.assertEqual(len(seen), 1, "the --check flow must consult the PC check exactly once")
        return seen[0]

    def test_qwen4_is_in_the_family_dict(self):
        """--check --model Qwen4 resolves to "qwen4" (not "glm"), which triggers the clang-cl check."""
        self.assertEqual(self.resolved_family(maya.QWEN4), "qwen4")

    def test_ling_and_mm3_are_in_the_family_dict(self):
        """LING and MM3 are also in the dict (they don't need clang-cl, but it should match choose_family's)."""
        self.assertEqual(self.resolved_family(maya.LING), "ling")
        self.assertEqual(self.resolved_family(maya.MM3), "minimax")


if __name__ == "__main__":
    unittest.main()