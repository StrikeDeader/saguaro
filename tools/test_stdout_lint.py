#!/usr/bin/env python3
"""tools/test_stdout_lint.py - the stdout lint (tools/lint/stdout_lint.py), PLAN-p1-stdout-swap item 2.

The lint passes on the repo (the engines' stdout carries only protocol lines: the served engines' mains go
through the protocol writer, the legacy files sit on the expiring allowlist, and the test programs - the
unit tests and the parity tools that print their checks by design - ride the lint's own allow rule, PLAN-
stdout-lint-141), a synthetic direct stdout write under a synthetic root fails it, the ratchet (a listed
file's count may go down, never up) and the expiring entries hold, the test-program rule allows a *_test.*
and a *_parity.* write outright, --update drops the test programs from the allowlist, comments / string
literals / other streams / the protocol writer's own spellings never count, and the engine main the plan
named - engines/qfn/src/program/generate.cpp - is clean.  CPU only, no GPU, no engine.
"""
import datetime as dt
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
LINT = os.path.join(HERE, "lint", "stdout_lint.py")
sys.path.insert(0, os.path.join(HERE, "lint"))

GENERATE_CPP = os.path.join(REPO, "engines", "qfn", "src", "program", "generate.cpp")


def run_lint(*extra):
    return subprocess.run([sys.executable, LINT, *extra], capture_output=True, text=True)


def write(repo, relpath, text):
    path = os.path.join(repo, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class StdoutLintTest(unittest.TestCase):
    def test_passes_on_the_repo(self):
        r = run_lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_synthetic_violation_fails(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/qfn/src/x.cpp", "void f() { std::printf(\"hi\\n\"); }\n")
            r = run_lint("--root", t, "--allowlist", os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("FAIL engines/qfn/src/x.cpp: 1 direct stdout write(s)", r.stdout)
            self.assertIn("printf", r.stdout)

    def test_test_program_allowed_by_rule(self):
        # (PLAN-stdout-lint-141: the unit tests and the parity tools print by design - no allowlist entry)
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/qfn/src/program/foo_test.cpp", "int main() { std::printf(\"ok\\n\"); return 0; }\n")
            write(t, "src/kernels/bar_parity.cpp", "int main() { std::printf(\"ok\\n\"); return 0; }\n")
            write(t, "engines/qfn/src/kernels/baz_test.cu", "__global__ void k() { if (blockIdx.x == 0) printf(\"ok\\n\"); }\n")
            r = run_lint("--root", t, "--allowlist", os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_ratchet_count_may_not_grow(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/core/legacy_tool.cpp", "void a() { std::printf(\"one\\n\"); }\nvoid b() { std::puts(\"two\"); }\n")
            allow = os.path.join(t, "allow.txt")
            write(t, "allow.txt", f"src/core/legacy_tool.cpp 1 expires:{(dt.date.today() + dt.timedelta(days=180)).isoformat()}\n")
            r = run_lint("--root", t, "--allowlist", allow)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("a new one since", r.stdout)

    def test_expired_entry_fails(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/core/legacy_tool.cpp", "void a() { std::printf(\"one\\n\"); }\n")
            allow = os.path.join(t, "allow.txt")
            write(t, "allow.txt", f"src/core/legacy_tool.cpp 1 expires:{(dt.date.today() - dt.timedelta(days=1)).isoformat()}\n")
            r = run_lint("--root", t, "--allowlist", allow)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("expired", r.stdout)

    def test_malformed_entry_is_an_error(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/qfn/src/x.cpp", "void f() { std::printf(\"hi\\n\"); }\n")
            allow = os.path.join(t, "allow.txt")
            write(t, "allow.txt", "engines/qfn/src/x.cpp 1\n")   # no expires:
            r = run_lint("--root", t, "--allowlist", allow)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("bad entry", r.stdout + r.stderr)

    def test_comments_strings_other_streams_and_the_writer_never_count(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "src/core/clean.cpp", "\n".join([
                "// std::printf(\"hi\\n\")",
                "/* std::puts(\"hi\") */",
                "const char* s = \"printf(1)\";",
                "void f() {",
                "    std::fprintf(stderr, \"hi\\n\");",
                "    std::fputs(\"hi\", stderr);",
                "    strata::platform::protocol_printf(\"ERR %s\\n\", \"x\");",
                "    strata::platform::protocol_write(buf.data(), buf.size());",
                "}",
                "",
            ]))
            r = run_lint("--root", t, "--allowlist", os.path.join(t, "missing.txt"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_update_drops_the_test_programs(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/qfn/src/program/foo_test.cpp", "int main() { std::printf(\"ok\\n\"); return 0; }\n")
            write(t, "src/core/legacy_tool.cpp", "void a() { std::printf(\"one\\n\"); }\n")
            allow = os.path.join(t, "allow.txt")
            r = run_lint("--root", t, "--allowlist", allow, "--update")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(allow, encoding="utf-8") as f:
                text = f.read()
            self.assertIn("src/core/legacy_tool.cpp", text)
            self.assertNotIn("foo_test.cpp", text)
            r = run_lint("--root", t, "--allowlist", allow)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_generate_cpp_is_clean(self):
        # (PLAN-stdout-lint-141: the engine main's seven direct stdout writes went through the protocol
        # writer - the file stays off the allowlist for good)
        import stdout_lint
        with open(GENERATE_CPP, encoding="utf-8", errors="replace") as f:
            self.assertEqual(stdout_lint.scan(f.read()), [],
                             "engines/qfn/src/program/generate.cpp writes straight to stdout again")

    def test_repo_allowlist_carries_no_test_program(self):
        # (the rule covers them by name - the allowlist keeps only the files that are neither tests nor clean)
        allow = os.path.join(REPO, "tools", "lint", "stdout_allowlist.txt")
        import stdout_lint
        with open(allow, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                ln = line.split("#", 1)[0].strip()
                if not ln:
                    continue
                parts = ln.split()
                self.assertEqual(len(parts), 3, f"{allow}:{lineno}: <path> <count> expires:<date>")
                self.assertFalse(stdout_lint.is_test_program(parts[0]),
                                 f"{allow}:{lineno}: a test program needs no entry (the lint's rule)")


if __name__ == "__main__":
    unittest.main()