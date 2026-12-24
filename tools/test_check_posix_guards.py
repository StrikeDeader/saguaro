"""tools/test_check_posix_guards.py - the POSIX-header guard (tools/check_posix_guards.py, PLAN-rc2-windows-nc-gl
step 2 / rc2's F2) must fail on a POSIX-only header the Windows build reaches - bare, behind a Windows-only
block, under a condition its reader cannot take - and leave the tree's own guarded ones, the MSVC-provided
headers (fcntl.h, sys/stat.h, ...) and prose alone; the tree itself must be clean.  Mini repos in a temporary
folder under the ignored scratch/; no compiler, no GPU.

    python -m unittest tools.test_check_posix_guards
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_posix_guards as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class PosixGuards(unittest.TestCase):
    def repo(self, files):
        # temp trees stay under the worktree's git-ignored scratch/ (the house rule), never the system temp
        scratch = REPO / "scratch"
        scratch.mkdir(exist_ok=True)
        d = Path(tempfile.mkdtemp(prefix="posix-guards-", dir=str(scratch)))
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        for rel, text in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return d

    def offenders(self, root):
        found, _ = C.scan(root)
        return [(p.relative_to(root).as_posix(), line, hdr) for p, line, hdr in found]

    def test_the_tree_is_clean(self):
        found, n = C.scan(REPO)
        self.assertGreater(n, 100)
        self.assertEqual(found, [], "\n".join(f"{p}:{line}: {h}" for p, line, h in found))

    def test_unguarded_includes_fail(self):
        root = self.repo({
            "models/nemochonk/model/a.cpp": "#include <unistd.h>\n#include <sys/mman.h>\n",
            "models/glimmer/kernels/b.cpp": "#include <pthread.h>\n#include <linux/futex.h>\n#include <mach/mach.h>\n",
        })
        got = self.offenders(root)
        self.assertEqual([h for _, _, h in got],
                         ["unistd.h", "sys/mman.h", "pthread.h", "linux/futex.h", "mach/mach.h"])
        self.assertEqual([(f, ln) for f, ln, _ in got],
                         [("models/nemochonk/model/a.cpp", 1), ("models/nemochonk/model/a.cpp", 2),
                          ("models/glimmer/kernels/b.cpp", 1), ("models/glimmer/kernels/b.cpp", 2),
                          ("models/glimmer/kernels/b.cpp", 3)])

    def test_the_tree_guards_pass(self):
        # the shapes the tree itself uses (the sweep's fixed and pre-existing guards): each must pass
        root = self.repo({
            "app/model_host/x.hpp": "#if defined(__linux__)\n#include <unistd.h>\n#endif\n",
            "runtime/platform/src/y.cpp": "#ifndef _WIN32\n#include <sys/mman.h>\n#include <sys/resource.h>\n"
                                          "#include <unistd.h>\n#endif\n",
            "runtime/mem/include/saguaro/mem/z.hpp": "#if !defined(_WIN32)\n#include <pthread.h>\n#endif\n",
            "runtime/mem/platform/mac/w.hpp": "#if defined(__APPLE__)\n#include <mach/mach.h>\n"
                                              "#include <sys/sysctl.h>\n#endif\n",
            "runtime/serve/src/s.cpp": "#if defined(_WIN32)\n#include <io.h>\n#else\n#include <unistd.h>\n#endif\n",
            "models/nemochonk/model/n.cpp": "#if defined(__linux__)\n#include <unistd.h>\n#elif defined(_WIN32)\n"
                                            "#include <io.h>\n#endif\n",
            # nested: one false guard anywhere in the chain takes the block out of the Windows build's reach
            "models/glimmer/kernels/deep.cpp": "#if !defined(_WIN32)\n#if defined(__APPLE__)\n"
                                               "#include <mach/mach_vm.h>\n#endif\n#endif\n",
            # `#if 0`'s dead branch is not compiled; its #else is (the house rule, check_win_macros.py's N4)
            "runtime/artifact/src/dead.cpp": "#if 0\n#include <unistd.h>\n#else\n#include <fcntl.h>\n#endif\n",
        })
        self.assertEqual(self.offenders(root), [])

    def test_a_posix_header_in_a_windows_only_block_fails(self):
        # the broken shape the check exists for: the include is compiled exactly where MSVC has no such header
        root = self.repo({
            "models/nemochonk/model/w.cpp": "#ifdef _WIN32\n#include <dlfcn.h>\n#endif\n"
                                            "#if defined(_WIN32)\n#include <unistd.h>\n#endif\n",
        })
        got = self.offenders(root)
        self.assertEqual([(ln, h) for _, ln, h in got], [(2, "dlfcn.h"), (5, "unistd.h")])

    def test_the_msvc_provided_and_other_headers_are_not_flagged(self):
        root = self.repo({
            "runtime/artifact/src/ok.cpp": "#include <fcntl.h>\n#include <sys/stat.h>\n#include <sys/types.h>\n"
                                           "#include <sys/time.h>\n#include <signal.h>\n#include <errno.h>\n",
            "models/nemochonk/model/win.cpp": "#include <windows.h>\n#include <io.h>\n#include <process.h>\n"
                                              "#include <intrin.h>\n#include <immintrin.h>\n",
            "models/glimmer/kernels/cpu.cpp": "#if defined(_MSC_VER)\n#include <intrin.h>\n#else\n"
                                              "#include <cpuid.h>\n#endif\n",
            "models/nemochonk/model/gpu.cpp": "#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n"
                                              "#include <nccl.h>\n#include <hip/hip_runtime.h>\n",
        })
        self.assertEqual(self.offenders(root), [])

    def test_prose_and_literals_are_not_includes(self):
        root = self.repo({
            "app/model_host/doc.cpp": "// #include <unistd.h>\n/* #include <sys/mman.h> */\n"
                                      "const char* s = \"#include <pthread.h>\";\n"
                                      "const char* r = R\"(keep\n#include <dlfcn.h>\n)raw\";\n",
        })
        self.assertEqual(self.offenders(root), [])

    def test_an_unreadable_condition_counts_as_reached(self):
        # no false negatives, the house rule: a condition the reader cannot take (a function call) keeps the
        # block scanned - a POSIX include under it is an offender, not a pass
        root = self.repo({
            "runtime/serve/src/q.cpp": "#if HAVE_UNISTD(1, 2)\n#include <unistd.h>\n#endif\n",
            "app/model_host/r.cpp": "#if defined(_WIN32) && SOME_CALL(x)\n#include <sys/mman.h>\n#endif\n",
        })
        got = self.offenders(root)
        self.assertEqual([(ln, h) for _, ln, h in got], [(2, "unistd.h"), (2, "sys/mman.h")])

    def test_the_line_numbers_are_the_files_own(self):
        root = self.repo({
            "models/glimmer/tests/t.cpp": "namespace g {\n\n\n// a comment\n#include <unistd.h>\n\n"
                                          "const char* s = \"#include <sys/wait.h>\";\n"
                                          "#ifndef _WIN32\n#include <unistd.h>\n#endif\n",
        })
        got = self.offenders(root)
        self.assertEqual([(ln, h) for _, ln, h in got], [(5, "unistd.h")])


if __name__ == "__main__":
    unittest.main()