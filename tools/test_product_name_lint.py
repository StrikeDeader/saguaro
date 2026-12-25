#!/usr/bin/env python3
"""tools/test_product_name_lint.py - the D-069 product-name lint (tools/lint/product_name.py).

The lint passes on the repo (the five sanctioned entries each carry their reason), a synthetic product name
in a regex, a comparison, an `in`, a strstr or a std::regex pattern fails it, display text / comments /
docstrings / tests (*_test.cpp, test_*.py) / tools/card_tests never count, the allowlist turns a failure
into a pass (file or directory entry) and an entry without a reason is an error (exit 2), and the plan's
tokens (T4, T40, P40, P4, V100, RTX, GeForce, Radeon, 9070) are all in the list.  A regression guard: a
name inside a \\b...\\b regex pattern is caught (the lookbehind accepts the assertion's "b").  CPU only,
no GPU, no engine.
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
LINT = os.path.join(HERE, "lint", "product_name.py")
ALLOW = os.path.join(HERE, "lint", "product_name_allow.txt")
sys.path.insert(0, os.path.join(HERE, "lint"))

PLAN_TOKENS = {"T4", "T40", "P40", "P4", "V100", "RTX", "GeForce", "Radeon", "9070"}


def run_lint(root=None, allowlist=None):
    cmd = [sys.executable, LINT]
    if root is not None:
        cmd.append(root)
    if allowlist is not None:
        cmd += ["--allowlist", allowlist]
    return subprocess.run(cmd, capture_output=True, text=True)


def write(repo, relpath, text):
    path = os.path.join(repo, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_allow(repo, text):
    path = os.path.join(repo, "allow.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


class ProductNameLintTest(unittest.TestCase):
    def test_passes_on_the_repo(self):
        r = run_lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_synthetic_python_violation_fails(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "families/x.py", "\n".join([
                "import re",
                "def f(name):",
                '    if re.search(r"\\bTesla T4\\b", name):     # a name in a regex (inside \\b...\\b)',
                "        return 1",
                '    if name == "RTX 3090":                     # a name in a comparison',
                "        return 2",
                '    if "V100" in name:                         # a name in an `in`',
                "        return 3",
                "    return 0",
                ""]))
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("families/x.py", r.stdout)
            for tok in ("Tesla", "T4", "RTX", "V100"):
                self.assertIn(tok, r.stdout)

    def test_synthetic_cpp_violation_fails(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/x.cu", "\n".join([
                "const char* f(const char* name) {",
                '    if (strstr(name, "Tesla T4")) return "a";',
                '    if (strcmp(name, "RTX 3090") == 0) return "b";',
                '    return "c";',
                ""]))
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("src/x.cu", r.stdout)
            self.assertIn("Tesla", r.stdout)
            self.assertIn("RTX", r.stdout)

    def test_text_comments_docstrings_tests_and_card_tests_are_free(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "families/x.py", "\n".join([
                '"""Docstring mentioning Tesla T4 and RTX 3090."""',
                "# A comment about the Tesla P40 and the Radeon RX 9070.",
                "def f():",
                '    """Another docstring: a V100."""',
                '    say("measured on 4x Tesla T4")        # display text: not a decision context',
                '    return "Tesla T4 is fast"             # a returned string: not a comparison',
                ""]))
            write(t, "serve/test_quality.py", "\n".join([   # a test file: free
                "import re",
                "def f(name):",
                '    return bool(re.search(r"\\bT4\\b", name))',
                ""]))
            write(t, "tools/card_tests/x.py", "\n".join([  # card_tests: free
                "def f(name):",
                '    return name == "Tesla T4"',
                ""]))
            write(t, "src/y_test.cu", "\n".join([           # a C++ test file: free
                "void f() { const char* n = \"Tesla T4\"; (void) n; }",
                ""]))
            r = run_lint(t, os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_file_entry_allows(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "families/x.py", 'def f(name):\n    return name == "Tesla T4"\n')
            allow = write_allow(t, "families/x.py\tthe measured gate: display only\n")
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_directory_entry_allows(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "families/x.py", 'def f(name):\n    return name == "RTX 3090"\n')
            allow = write_allow(t, "families/\tdisplay labels name the measured cards\n")
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_entry_without_reason_is_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "families/x.py", 'def f(name):\n    return name == "Tesla T4"\n')
            allow = write_allow(t, "families/x.py\n")        # no reason beside it
            r = run_lint(t, allow)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_every_allowlist_entry_has_a_reason(self):
        with open(ALLOW, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split("\t")
                self.assertEqual(len(parts), 2, f"{ALLOW}:{lineno}: path<TAB>reason")
                self.assertTrue(parts[0].strip() and parts[1].strip(),
                                f"{ALLOW}:{lineno}: an entry needs a reason beside it")

    def test_plan_tokens_are_all_there(self):
        import product_name
        self.assertTrue(PLAN_TOKENS <= set(product_name.TOKENS),
                        f"missing: {PLAN_TOKENS - set(product_name.TOKENS)}")


if __name__ == "__main__":
    unittest.main()