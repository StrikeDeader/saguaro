"""tools/win_syntax_check.py: the clang command lines it builds for the Windows cross check (CUDA host, .cu host side,
HIP host side for engines/qfn and the top project), the GNU-extension -Werror flags it adds and the clangs that
keep them, the __builtin_ scan over a file's preprocessor conditionals, the files the AMD build skips, which files
a bare run, --all, --targets or the FILE arguments (a directory: everything under it) pick from any project's
compile database, and - with SAGUARO_WIN_SYNTAX set to "<xwin splat dir>:<clang>" - a live check of a small source
against the MSVC headers
(skipped without).

    python -m unittest tools.test_win_syntax_check -v
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import win_syntax_check as W  # noqa: E402

REPO = W.REPO


def entry(f, cmd):
    return {"directory": "/b", "file": f, "command": cmd}


class Flags(unittest.TestCase):
    def test_keeps_includes_defines_std_isa_drops_linux_toolkit_and_march(self):
        e = entry("x.cpp", "/usr/bin/c++ -DA=1 -I/inc -isystem /usr/local/cuda-13.1/targets/x86_64-linux/include "
                           "-isystem /other -O3 -std=c++20 -march=native -mavx2 -Wall -o x.o -c x.cpp")
        self.assertEqual(W.flags_of(e), ["-DA=1", "-I/inc", "-isystem", "/other", "-std=c++20", "-mavx2"])

    def test_nvcc_line(self):
        e = entry("k.cu", '/usr/local/cuda/bin/nvcc -forward-unknown-to-host-compiler -DV=\\"1\\" -I/inc -O3 '
                          '"--generate-code=arch=compute_75,code=[compute_75,sm_75]" -x cu -c k.cu -o k.o')
        self.assertEqual(W.flags_of(e), ['-DV="1"', "-I/inc"])


class Commands(unittest.TestCase):
    sysinc = [Path("/r/include"), Path("/x/crt/include")]

    def test_cpp_targets_windows_msvc(self):
        f = str(REPO / "engines/qfn/src/core/layer.cpp")
        c = W.command(f, entry(f, "c++ -I/i -c x"), "clang", self.sysinc)
        self.assertEqual(c[0], "clang")
        for x in ("--target=x86_64-pc-windows-msvc", "-fms-compatibility", "-fsyntax-only", "-nostdinc"):
            self.assertIn(x, c)
        self.assertEqual(c[-1], f)
        self.assertIn(str(Path("/x/crt/include")), c)   # (the path as the platform renders it: backslashes on
                                                        #  Windows - that is what the clang there takes)
        self.assertNotIn("cuda", c)

    def test_cu_host_side(self):
        f = str(REPO / "engines/qfn/src/core/pinned.cu")
        c = W.command(f, entry(f, "nvcc -I/i -x cu -c x"), "clang", self.sysinc, cuda=Path("/cuda"))
        self.assertIn("--cuda-host-only", c)
        self.assertIn(f"--cuda-path={Path('/cuda')}", c)

    def test_qfn_hip_forces_its_three_shims(self):
        f = str(REPO / "engines/qfn/src/program/generate.cpp")
        c = W.command(f, entry(f, "c++ -c x"), "clang", self.sysinc, hip=Path("/rocm"))
        forced = [c[i + 1] for i, x in enumerate(c) if x == "-include"]
        self.assertEqual([Path(p).name for p in forced], ["hip_qfn_pre.h", "cuda_runtime.h", "hip_qfn_post.h"])
        self.assertIn("-DSAGUARO_USE_HIP=1", c)
        self.assertNotIn("--offload-host-only", c)   # (a .cpp: host C++ with the HIP headers)

    def test_qfn_hip_ggml_side_takes_no_shims(self):
        f = str(REPO / "engines/qfn/src/prefill/moe_mmq.cu")
        c = W.command(f, entry(f, "nvcc -c x"), "clang", self.sysinc, hip=Path("/rocm"))
        self.assertIn("-DGGML_USE_HIP=1", c)
        self.assertIn("--offload-host-only", c)
        self.assertNotIn("-DSAGUARO_USE_HIP=1", c)

    def test_top_project_hip_uses_maya_compat(self):
        f = str(REPO / "src/hy4/hy4_model.cu")
        c = W.command(f, entry(f, "nvcc -c x"), "clang", self.sysinc, hip=Path("/rocm"), arch="gfx1100")
        self.assertIn("-DMAYA_USE_HIP=1", c)
        self.assertIn('-DMAYA_HIP_ARCHS="gfx1100"', c)
        self.assertIn(str(W.COMPAT / "cuda_runtime.h"), c)
        # (tools/hip_syntax_check.py's command(): the IQ experts' define and the ggml header dir ride along)
        self.assertIn("-DMAYA_NATIVE_EXPERTS=1", c)
        self.assertIn(f"-I{REPO / 'third_party' / 'ggml'}", c)

    def test_hip_skips_cuda_only_files(self):
        self.assertTrue(W.hip_skipped(str(REPO / "engines/qfn/src/prefill/mmq_kq_lib.cu")))
        self.assertTrue(W.hip_skipped("/b/mmq_tab_kq/mmq-tab-q4_k.cu"))
        # (the same with the separators the platform writes: on Windows a database path carries backslashes)
        self.assertTrue(W.hip_skipped(str(Path("/") / "b" / "mmq_tab_kq" / "mmq-tab-q4_k.cu")))
        self.assertTrue(W.hip_skipped(str(REPO / "src/kernels/peer_probe.cu")))
        self.assertFalse(W.hip_skipped(str(REPO / "engines/qfn/src/core/layer.cpp")))


class Selection(unittest.TestCase):
    def test_default_targets_per_project(self):
        self.assertEqual(W.default_targets({"/b/engines/qfn/src/core/layer.cpp": None}), W.QFN_TARGETS)
        self.assertEqual(W.default_targets({"/b/src/hy4/hy4_model.cu": None}), W.TOP_TARGETS)
        # (the same paths as the platform writes them: on Windows a database's keys carry backslashes)
        self.assertEqual(W.default_targets({str(Path("/") / "b" / "engines/qfn/src/core/layer.cpp"): None}),
                         W.QFN_TARGETS)
        self.assertEqual(W.default_targets({str(Path("/") / "b" / "src/hy4/hy4_model.cu"): None}), W.TOP_TARGETS)

    def test_default_targets_sees_a_backslashed_key_on_the_windows_arm(self):
        # (_sep() reads os.name at call time, so patching it to "nt" here walks the Windows arm on any
        # platform: a database whose keys carry backslashes is the qfn project's when the marker matches
        # on the slash form.  Without the '/'-marker fix the raw backslashed key is matched and this
        # answers the top project's targets - the test fails on that code.)
        with mock.patch.object(os, "name", "nt"):
            self.assertEqual(W.default_targets({r"C:\b\engines\qfn\src\core\layer.cpp": None}), W.QFN_TARGETS)
            self.assertEqual(W.default_targets({r"C:\b\src\hy4\hy4_model.cu": None}), W.TOP_TARGETS)

    def test_chosen_names_files_and_expands_directories(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "src" / "sub").mkdir(parents=True)
            (root / "tests").mkdir()
            by = {str(root / "src/a.cpp"): None, str(root / "src/sub/b.cu"): None, str(root / "tests/c.cpp"): None}
            self.assertEqual(W.chosen(by, [str(root / "src")], None, None),
                             {str(root / "src/a.cpp"), str(root / "src/sub/b.cu")})
            self.assertEqual(W.chosen(by, [str(root / "src/a.cpp")], None, None), {str(root / "src/a.cpp")})

    @unittest.skipUnless(shutil.which("ninja"), "ninja not on PATH")
    def test_target_sources_reads_ninja_and_says_unknown_targets(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "src").mkdir()
            Path(t, "build.ninja").write_text("rule cc\n  command = touch $out\nbuild x.cpp.o: cc src/x.cpp\n")
            self.assertEqual(W.target_sources(root, ["x.cpp.o"]), {str((root / "src/x.cpp").resolve())})
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(W.target_sources(root, ["nosuch"]), set())
            self.assertIn("nosuch", err.getvalue())


class GnuExtFlags(unittest.TestCase):
    def test_vla_error_is_always_on(self):
        f = str(REPO / "engines/qfn/src/core/layer.cpp")
        c = W.command(f, entry(f, "c++ -I/i -c x"), "clang", Commands.sysinc)
        self.assertIn("-Werror=vla", c)

    def test_probed_extras_join_the_line_in_every_mode(self):
        f = str(REPO / "engines/qfn/src/core/layer.cpp")
        extras = ["-Werror=vla-cxx-extension", "-Werror=gnu-case-range"]
        c = W.command(f, entry(f, "c++ -I/i -c x"), "clang", Commands.sysinc, extras=extras)
        for x in extras:
            self.assertIn(x, c)
        c = W.command(f, entry(f, "nvcc -I/i -x cu -c x"), "clang", Commands.sysinc, hip=Path("/rocm"), extras=extras)
        for x in extras:
            self.assertIn(x, c)

    @unittest.skipIf(sys.platform == "win32", "the fake clangs are shell scripts")
    def test_probe_keeps_what_clang_knows_and_drops_what_it_does_not(self):
        with tempfile.TemporaryDirectory() as t:
            def fake(name, body):
                p = Path(t, name)
                p.write_text("#!/bin/sh\n" + body + "\n")
                p.chmod(0o755)
                return str(p)
            ok = fake("clang-ok", "exit 0")
            unknown = fake("clang-unknown", 'echo "clang: warning: unknown warning option" 1>&2\nexit 0')
            broken = fake("clang-broken", "exit 1")
            self.assertEqual(W.probe_flags(ok, ["-Werror=x", "-Werror=y"]), ["-Werror=x", "-Werror=y"])
            self.assertEqual(W.probe_flags(unknown, ["-Werror=x"]), [])
            self.assertEqual(W.probe_flags(broken, ["-Werror=x"]), [])


class BuiltinScan(unittest.TestCase):
    """The scan's guard model: a conditional over a macro the MSVC host pass (cl.exe, and nvcc's host pass) does
    not define is code the Windows build never compiles; a project macro's guard it cannot decide and reports."""

    def scan(self, src):
        return W.builtin_scan(src)

    def test_unguarded_use_is_a_finding(self):
        hits = self.scan("int f() { return __builtin_ctzll(1); }\n")
        self.assertEqual([(h[0], h[2]) for h in hits], [(1, "")])

    def test_gnu_cc_cuda_arch_hipcc_and_x86_guards_hide_it(self):
        self.assertEqual(self.scan("#ifdef __GNUC__\n__builtin_ctzll(1);\n#endif\n"), [])
        self.assertEqual(self.scan("#if defined(__CUDA_ARCH__)\n__builtin_trap();\n#endif\n"), [])
        self.assertEqual(self.scan("#if defined(__HIPCC__)\n__builtin_amdgcn_perm(1);\n#endif\n"), [])
        self.assertEqual(self.scan("#if defined(__x86_64__) && !defined(_WIN32)\n"
                                   "__builtin_cpu_supports(\"avx2\");\n#endif\n"), [])
        self.assertEqual(self.scan("#if defined(__gfx906__)\n__builtin_amdgcn_fence(1);\n#endif\n"), [])

    def test_the_branches_msvc_takes_are_findings(self):
        self.assertEqual(len(self.scan("#ifndef __GNUC__\n__builtin_ctzll(1);\n#endif\n")), 1)
        hits = self.scan("#if defined(__HIPCC__)\n__builtin_amdgcn_wave_barrier();\n#else\n__builtin_trap();\n#endif\n")
        self.assertEqual([(h[0], h[2]) for h in hits], [(4, "#else")])
        # nvcc defines __CUDACC__ for the host pass too: cl.exe compiles what sits under it
        self.assertEqual(len(self.scan("#if defined(__CUDACC__)\n__builtin_trap();\n#endif\n")), 1)

    def test_an_earlier_taken_branch_hides_the_elif_and_else(self):
        src = ("#if defined(_MSC_VER)\nint a;\n"
               "#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))\n__builtin_cpu_init();\n"
               "#else\n__builtin_trap();\n#endif\n")
        self.assertEqual(self.scan(src), [])

    def test_mixed_and_or(self):
        # U && F is F and U || F is U (a project macro could be defined); F && anything is F
        self.assertEqual(self.scan("#if defined(__GNUC__) && defined(SOMETHING)\n__builtin_ctz(1);\n#endif\n"), [])
        self.assertEqual(self.scan("#if defined(MAYA_USE_HIP) && (defined(__GFX10__) || defined(__GFX11__) || "
                                   "defined(__GFX12__))\n__builtin_amdgcn_x();\n#endif\n"), [])
        self.assertEqual(len(self.scan("#if defined(MAYA_USE_HIP) || defined(__gfx906__)\n"
                                       "__builtin_amdgcn_s_sleep(1);\n#endif\n")), 1)

    def test_a_project_macro_guard_is_reported_with_its_condition(self):
        hits = self.scan("#if defined(SAGUARO_WMMA_GFX11)\n__builtin_amdgcn_wmma();\n#endif\n")
        self.assertEqual([(h[0], h[2]) for h in hits], [(2, "defined(SAGUARO_WMMA_GFX11)")])

    def test_zero_block_and_undecidable_comparisons(self):
        self.assertEqual(self.scan("#if 0\n__builtin_trap();\n#endif\n"), [])
        self.assertEqual(len(self.scan("#if HIP_VERSION_MAJOR < 7\n__builtin_trap();\n#endif\n")), 1)
        self.assertEqual(self.scan("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750\n"
                                   "__builtin_trap();\n#endif\n"), [])

    def test_comments_are_not_uses(self):
        self.assertEqual(self.scan("// MSVC has no __builtin_ctzll\n/* __builtin_trap() */\n"
                                   "int f() { return 1; }\n"), [])
        hits = self.scan("/* a\n__builtin_trap()\nb */\nint g() { return __builtin_ctzll(1); }\n")
        self.assertEqual([h[0] for h in hits], [4])

    def test_condition_may_span_lines(self):
        src = "#if defined(__HIPCC__) && \\\n    defined(__GFX11__)\n__builtin_amdgcn_perm(1);\n#endif\n"
        self.assertEqual(self.scan(src), [])

    def test_a_macro_definition_is_a_finding(self):
        self.assertEqual([h[0] for h in self.scan("#define CUDART_INF_F __builtin_huge_valf()\n")], [1])

    def test_line_numbers_are_the_files_own(self):
        src = "a\nb\n#ifdef __GNUC__\nc\n#endif\n__builtin_ctz(1)\n"
        self.assertEqual([h[0] for h in self.scan(src)], [6])


@unittest.skipUnless(os.environ.get("SAGUARO_WIN_SYNTAX"), "SAGUARO_WIN_SYNTAX=<xwin dir>:<clang> not set")
class Live(unittest.TestCase):
    """windows.h's `small` macro and MSVC's file_clock (no to_sys) - the two traps engines/qfn met - are what clang
    sees with the MSVC headers: a source that avoids them passes, one that falls in fails."""

    def check(self, src: str) -> int:
        xwin, clang = os.environ["SAGUARO_WIN_SYNTAX"].split(":", 1)
        with tempfile.TemporaryDirectory() as t:
            f = Path(t, "w.cpp")
            f.write_text(src)
            Path(t, "compile_commands.json").write_text(json.dumps(
                [{"directory": t, "file": str(f), "command": f"c++ -std=c++20 -c {f}"}]))
            return W.main(["--compdb", t, "--xwin", xwin, "--clang", clang, str(f)])

    def test_pass_and_fail(self):
        good = ("#include <windows.h>\n#undef small\n#include <chrono>\n#include <filesystem>\n"
                "int f() { int small = 1; auto t = std::filesystem::file_time_type::clock::now();\n"
                "  (void) std::chrono::clock_cast<std::chrono::system_clock>(t); return small; }\n")
        self.assertEqual(self.check(good), 0)
        bad = "#include <windows.h>\n#include <rpc.h>\nint f() { int small = 1; return small; }\n"
        self.assertEqual(self.check(bad), 1)


if __name__ == "__main__":
    unittest.main()
