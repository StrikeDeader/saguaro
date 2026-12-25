"""tools/test_check_win_macros.py - the Windows-macro guard (tools/check_win_macros.py, GitHub #31) must fail on a
reintroduced SDK macro word used as an identifier, leave prose and longer names alone, and hold the NOMINMAX rule;
win-far-small-14's review N2 (winsock2.h / ole2.h pull windows.h in; the qualified `::min(` / `::max(` the
numeric_limits<T>::max() form is) and N4 (the lines the Windows build never compiles - `#undef`, `#if 0`,
`#ifndef _WIN32`, the Metal guards, the Metal tree - are no offenders) must hold too; and the tree itself must be
clean.  Mini repos in a temporary folder under the ignored scratch/; no compiler, no GPU.

    python -m unittest tools.test_check_win_macros
"""
import io
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_win_macros as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GLOBAL = "if(WIN32)\n  add_compile_definitions(NOMINMAX)\nendif()\n"


class WinMacros(unittest.TestCase):
    def repo(self, files, top_cmake=GLOBAL, qfn_cmake=GLOBAL):
        # temp trees stay under the worktree's git-ignored scratch/ (the house rule), never the system temp
        scratch = REPO / "scratch"
        scratch.mkdir(exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="win-macros-", dir=str(scratch)))
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "engines/qfn").mkdir(parents=True)
        (d / "CMakeLists.txt").write_text(top_cmake)
        (d / "engines/qfn/CMakeLists.txt").write_text(qfn_cmake)
        for rel, text in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return d

    def offenders(self, root):
        found, _ = C.scan(root)
        return [(p.relative_to(root).as_posix(), line, what) for p, line, what in found]

    def test_the_tree_is_clean(self):
        found, n = C.scan(REPO)
        self.assertGreater(n, 100)
        self.assertEqual(found, [], "\n".join(f"{p}:{line}: {w}" for p, line, w in found))

    def test_the_issue_31_names_fail(self):
        root = self.repo({
            "engines/qfn/include/saguaro_qfn/core/read_backing.hpp": "inline int f() {\n    size_t far = 0;\n    return far;\n}\n",
            "engines/qfn/include/saguaro_qfn/program/admit_first.hpp": "inline bool g(bool head, bool small) { return small; }\n",
            "src/ik2/k.cuh": "namespace ik2::k::pascal { void on(); }\n",
            "src/x.cpp": "enum class Kind { OK, ERROR };\nint IGNORE = 0;\n",
        })
        got = self.offenders(root)
        words = sorted({w.split("`")[1] for _, _, w in got})
        self.assertEqual(words, ["ERROR", "IGNORE", "far", "pascal", "small"])
        self.assertIn(("engines/qfn/include/saguaro_qfn/core/read_backing.hpp", 2, "`far` as an identifier"), got)
        self.assertEqual(sum(1 for p, _, _ in got if p.endswith("read_backing.hpp")), 2)   # (each use)

    def test_win32_aw_dispatch_names_fail(self):
        # win-far-small-14 N3 / rc-owed-small NIT-3: the A/W dispatch base names are guarded - an identifier that
        # collides with one is an offender; the explicit A/W forms the tree actually calls are not (the regex is
        # whole-word, so CreateEventA / SendMessageW do not match the base name they dispatch to)
        root = self.repo({"src/h.cpp": "int CreateEvent = 0;\nvoid SendMessage() {}\nbool DeleteFile = true;\n",
                          "src/i.cpp": "HANDLE a = CreateEventA(0, 0, 0, 0);\n"
                                       "HANDLE b = SendMessageW(0, 0, 0, 0, 0);\n"})
        got = self.offenders(root)
        words = sorted({w.split("`")[1] for _, _, w in got})
        self.assertEqual(words, ["CreateEvent", "DeleteFile", "SendMessage"])
        self.assertEqual(sorted({p for p, _, _ in got}), ["src/h.cpp"])   # only the base-name file; the A/W forms are clean

    def test_prose_literals_and_longer_names_are_not_code(self):
        root = self.repo({"src/y.cpp": (
            "// a far read, a small one: the near pages\n"
            "/* ERROR and interface in a comment */\n"
            "const char* s = \"far small near\";\n"
            "const char c = 'x';\n"
            "const char* r = R\"x(small far)x\";\n"
            "bool small_read(int far_pos) { return far_pos > INFINITY_ROWS; }\n")})
        self.assertEqual(self.offenders(root), [])

    def test_outside_the_windows_set_is_not_scanned(self):
        root = self.repo({"tests/t.cpp": "int far = 0;\n", "bench/b.cpp": "int small = 0;\n"})
        self.assertEqual(self.offenders(root), [])

    def test_windows_h_without_a_global_nominmax(self):
        files = {"src/core/p.cu": "#ifdef _WIN32\n#include <windows.h>\n#endif\nint a = std::min(1, 2);\n",
                 "src/core/q.cu": "#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n#include <windows.h>\n"
                                  "int a = std::min(1, 2);\n"}
        # the top project sets it: both files are fine
        self.assertEqual(self.offenders(self.repo(files)), [])
        # it does not (or only in a comment): p.cu must define it, and its bare std::min breaks
        for top in ("", "# if(WIN32) add_compile_definitions(NOMINMAX) endif()\n"):
            got = self.offenders(self.repo(files, top_cmake=top))
            self.assertEqual([(p, line) for p, line, _ in got], [("src/core/p.cu", 2), ("src/core/p.cu", 4)], got)
            self.assertIn("without NOMINMAX", got[0][2])
            self.assertIn("std::min(", got[1][2])

    def test_an_unguarded_nominmax_define_fails(self):
        files = {"src/a.cpp": "#define WIN32_LEAN_AND_MEAN\n#define NOMINMAX\n#include <windows.h>\n",
                 "src/b.cpp": "#ifndef NOMINMAX\n#define NOMINMAX   // why\n#endif\n#include <windows.h>\n"}
        got = self.offenders(self.repo(files))
        self.assertEqual([(p, line) for p, line, _ in got], [("src/a.cpp", 2)], got)
        self.assertIn("#ifndef NOMINMAX", got[0][2])

    def test_the_forms_that_survive_min_max(self):
        root = self.repo({"src/z.cpp": "#include <windows.h>\nint a = (std::min)(1, 2);\nint b = std::max<int>(1, 2);\n"
                                       "int c = (std::numeric_limits<int>::max)();\n"},
                         top_cmake="")
        self.assertEqual([w for _, _, w in self.offenders(root)],
                         ["<windows.h> without NOMINMAX: its CMake project does not set it for every target, so this "
                          "file must define it before the include"])

    def test_winsock2_and_ole2_pull_windows_h_in(self):
        # N2: the two headers that include <windows.h> themselves reach the rule the same way - the include is
        # the offender (naming the header), and the bare / qualified min-max calls with it
        for hdr in ("winsock2", "ole2"):
            root = self.repo({"src/w.cpp": f"#include <{hdr}.h>\n"
                                           "int a = std::min(1, 2);\n"
                                           "int m = std::numeric_limits<int>::max();\n"}, top_cmake="")
            got = self.offenders(root)
            self.assertEqual([(p, line) for p, line, _ in got],
                             [("src/w.cpp", 1), ("src/w.cpp", 2), ("src/w.cpp", 3)], got)
            self.assertIn(f"<{hdr}.h> pulls <windows.h> in", got[0][2])
            self.assertIn("std::min(", got[1][2])
            self.assertIn("::max(", got[2][2])
            # the file's own NOMINMAX before the include: the reach is covered, the calls are not offenders
            root = self.repo({"src/w.cpp": f"#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n#include <{hdr}.h>\n"
                                           "int a = std::min(1, 2);\n"}, top_cmake="")
            self.assertEqual(self.offenders(root), [])

    def test_the_qualified_min_max_is_caught(self):
        # N2: any qualified `::min(` / `::max(` - the numeric_limits<T>::max() form and a namespace's own - in a
        # TU that gets windows.h without NOMINMAX; with the project's NOMINMAX the rule stays dormant
        root = self.repo({"src/q.cpp": "#include <windows.h>\n"
                                       "int a = std::numeric_limits<int>::max();\n"
                                       "int b = my::min(1, 2);\n"}, top_cmake="")
        got = self.offenders(root)
        self.assertEqual([(p, line) for p, line, _ in got],
                         [("src/q.cpp", 1), ("src/q.cpp", 2), ("src/q.cpp", 3)], got)
        self.assertIn("bare `::max(`", got[1][2])
        self.assertIn("bare `my::min(`", got[2][2])
        self.assertEqual(self.offenders(self.repo({"src/q.cpp": "#include <windows.h>\n"
                                       "int a = std::numeric_limits<int>::max();\n"})), [])

    def test_undef_lines_are_the_macros_removal_not_a_use(self):
        # N4: `#undef small` takes the macro away - the word after it is no identifier use; a real use still fails
        root = self.repo({"src/u.cpp": "#undef small\n#undef far\nint small = 1;\n"})
        got = self.offenders(root)
        self.assertEqual([(p, line) for p, line, _ in got], [("src/u.cpp", 3)], got)

    def test_if0_blocks_are_dead_code(self):
        # N4: the dead branch of `#if 0` compiles nowhere - its words and its windows.h are no offenders
        root = self.repo({"src/d.cpp": "#if 0\n"
                                       "int small = 1;\n"
                                       "#include <windows.h>\n"
                                       "int a = std::min(1, 2);\n"
                                       "#endif\n"
                                       "int near = 2;\n"}, top_cmake="")
        got = self.offenders(root)
        self.assertEqual([(p, line) for p, line, _ in got], [("src/d.cpp", 6)], got)

    def test_notwin32_blocks_are_not_windows_code(self):
        # N4: `#ifndef _WIN32` holds the non-Windows branch; its `#else` is the Windows one and is scanned;
        # `#if !defined(_WIN32)` is the same block; nesting is tracked per `#endif`
        root = self.repo({"src/n.cpp": "#ifndef _WIN32\n"
                                       "int small = 1;\n"
                                       "#ifdef FOO\n"
                                       "int far = 2;\n"
                                       "#endif\n"
                                       "#else\n"
                                       "int near = 3;\n"
                                       "#endif\n"
                                       "int pascal = 4;\n"})
        got = self.offenders(root)
        self.assertEqual([(p, line) for p, line, _ in got],
                         [("src/n.cpp", 7), ("src/n.cpp", 9)], got)
        root = self.repo({"src/n2.cpp": "#if !defined(_WIN32)\nint small = 1;\n#endif\n"})
        self.assertEqual(self.offenders(root), [])

    def test_metal_guard_blocks_are_not_windows_code(self):
        # N4: the Windows build never defines SAGUARO_GPU_METAL - the Metal-only branch is no offender, its
        # `#else` is; a file wholly under the guard (step_metal.hpp's shape) is blanked whole
        root = self.repo({"src/m.cpp": "#if defined(SAGUARO_GPU_METAL)\n"
                                       "int small = 1;\n"
                                       "#else\n"
                                       "int near = 2;\n"
                                       "#endif\n"
                                       "#ifdef SAGUARO_GPU_METAL\n"
                                       "int far = 3;\n"
                                       "#endif\n"})
        got = self.offenders(root)
        self.assertEqual([(p, line) for p, line, _ in got], [("src/m.cpp", 4)], got)
        root = self.repo({"src/m2.cpp": "#if defined(SAGUARO_GPU_METAL)\nint small = 1;\n#endif\n"})
        self.assertEqual(self.offenders(root), [])

    def test_the_metal_tree_is_not_scanned(self):
        # N4: engines/qfn/metal/ is the Mac build's own - never in the Windows scan set - and .mm is no EXT
        root = self.repo({"engines/qfn/metal/src/x.cpp": "int small = 0;\n",
                          "engines/qfn/src/y.mm": "int far = 0;\n"})
        self.assertEqual(self.offenders(root), [])

    def test_main_exit_code(self):
        bad = self.repo({"src/a.hpp": "struct S { int near; };\n"})
        good = self.repo({"src/a.hpp": "struct S { int nearby; };\n"})
        for root, rc in ((bad, 1), (good, 0)):
            argv, sys.argv = sys.argv, ["check_win_macros.py", str(root)]
            try:
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(C.main(), rc, out.getvalue())
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
