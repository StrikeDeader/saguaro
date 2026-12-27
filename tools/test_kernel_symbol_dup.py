"""tools/kernel_symbol_dup.py --program over small archives: what must fail, what must not."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).with_name("kernel_symbol_dup.py")
BORROWED = "template <class T> __attribute__((noinline)) int product(T x) { return (int) x + %s; }\n"


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("g++") and shutil.which("ar"), "needs g++ and ar")
class ProgramTest(unittest.TestCase):
    def run_on(self, *libs):
        """libs: (source name, text, defines) - one archive each, on one program's link line."""
        with tempfile.TemporaryDirectory() as d:
            ninja = []
            for i, (name, text, defines) in enumerate(libs):
                src, obj, lib = os.path.join(d, name), f"o{i}/{name}.o", f"lib{i}.a"
                Path(src).write_text(text)
                os.mkdir(os.path.join(d, f"o{i}"))
                subprocess.run(["g++", "-O1", "-c", src, "-o", obj, *defines.split()], cwd=d, check=True)
                subprocess.run(["ar", "qc", lib, obj], cwd=d, check=True)
                ninja += [f"build {obj}: CXX {src}\n  DEFINES = {defines}\n", f"build {lib}: AR {obj}\n"]
            ninja.append("build prog: LINK m.o\n  LINK_LIBRARIES = " + " ".join(f"lib{i}.a" for i in range(len(libs))) + "\n")
            Path(d, "build.ninja").write_text("\n".join(ninja))
            r = subprocess.run([sys.executable, str(TOOL), "--program", d, "prog"], capture_output=True, text=True)
            self.assertEqual(r.stderr, "")
            return r.returncode, r.stdout

    def test_two_versions_of_a_borrowed_template(self):
        one = BORROWED % "1" + "int a() { return product(1); }\n"
        two = BORROWED % "2" + "int b() { return product(1); }\n"
        code, out = self.run_on(("a.cpp", one, ""), ("b.cpp", two, ""))
        self.assertEqual(code, 1, out)
        self.assertIn("product<int>(int)", out)
        self.assertEqual(self.run_on(("a.cpp", one, ""), ("b.cpp", two, "-Dproduct=product_b"))[0], 0)

    def test_one_source_twice(self):
        src = "int f() { return N; }\n"
        self.assertEqual(self.run_on(("a.cpp", src, "-DN=1"), ("a.cpp", src, "-DN=1"))[0], 0)
        code, out = self.run_on(("a.cpp", src, "-DN=1"), ("a.cpp", src, "-DN=2"))
        self.assertEqual(code, 1, out)
        self.assertIn("other defines: -DN=1 | -DN=2", out)

    def test_two_sources(self):
        self.assertEqual(self.run_on(("a.cpp", "int f() { return 1; }\n", ""), ("b.cpp", "int f() { return 1; }\n", ""))[0], 1)

    def test_our_own_inline_function(self):
        text = "namespace saguaro { inline int g(int x) { return x + %d; } }\nint %s() { return saguaro::g(3); }\n"
        code, out = self.run_on(("a.cpp", text % (1, "a"), "-O0"), ("b.cpp", text % (1, "b"), "-O0 -fcf-protection=none"))
        self.assertEqual(code, 0, out)


if __name__ == "__main__":
    unittest.main()
