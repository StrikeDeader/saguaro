#!/usr/bin/env python3
"""tools/test_hex_escape_lint.py - the GitHub #35 hex-escape lint (tools/lint/hex_escape_lint.py).

The lint passes on the repo (the queue's literal is split, and the prose that quotes the broken one is a comment),
the reported bug itself fails it - a "\x01BGENI " literal, in a string and in a character literal alike - the
split literal passes, a whole code point written out (an emoji, a CJK character) passes, a two-digit escape
followed by a hex digit passes when the literal ends there, comments never count, a raw string is not scanned,
and every C-family extension the engines compile is scanned while Python is not.  CPU only, no GPU, no engine.
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
LINT = os.path.join(HERE, "lint", "hex_escape_lint.py")
sys.path.insert(0, os.path.join(HERE, "lint"))

import hex_escape_lint as L   # noqa: E402  (the scan itself, for the unit cases)


def run_lint(root=None):
    cmd = [sys.executable, LINT]
    if root is not None:
        cmd.append(root)
    return subprocess.run(cmd, capture_output=True, text=True)


def write(repo, relpath, text):
    path = os.path.join(repo, relpath)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def hits(text):
    return L.scan_text(text)


class HexEscapeLintTest(unittest.TestCase):
    def test_passes_on_the_repo(self):
        r = run_lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)

    def test_the_reported_bug_fails(self):
        # GitHub #35 as it was: the unsplit literal in adm_multi_run's test
        self.assertEqual(len(hits('if (l.rfind("\\x01BGENI ", 0) == 0) break;\n')), 1)

    def test_the_split_literal_passes(self):
        self.assertEqual(hits('if (l.rfind("\\x01" "BGENI ", 0) == 0) break;\n'), [])

    def test_a_char_literal_is_scanned_too(self):
        self.assertEqual(len(hits("char c = '\\x01B';\n")), 1)

    def test_the_byte_and_the_word_are_reported(self):
        got = hits('const char* s = "\\x01BGENI 3 4096";\n')
        self.assertEqual(len(got), 1)
        line, col, esc = got[0]
        self.assertEqual(line, 1)
        self.assertEqual(esc, "\\x01B")
        self.assertEqual('const char* s = "\\x01BGENI 3 4096";\n'[col - 1 : col + 3], "\\x01")

    def test_a_two_digit_escape_is_never_an_offender(self):
        self.assertEqual(hits('const char* s = "\\x01" "BGEN ";\n'), [])
        self.assertEqual(hits("char c = '\\x01';\n"), [])

    def test_a_whole_code_point_passes(self):
        # an emoji / a CJK character written out: above a byte, and the literal ends right after the run
        self.assertEqual(hits('const char* e = "\\U0001F600"; const char* x = "\\x1F4B4";\n'), [])
        self.assertEqual(hits('const char* x = "\\x4E2D";\n'), [])

    def test_a_run_above_a_byte_followed_by_text_fails(self):
        # the escape ate the start of the text after it
        self.assertEqual(len(hits('const char* s = "\\x41BG";\n')), 1)

    def test_comments_are_not_scanned(self):
        self.assertEqual(hits('// the literal was "\\x01BGENI " and never matched\n'), [])
        self.assertEqual(hits('/* "\\x01BGENI " */\nint x;\n'), [])
        self.assertEqual(hits('int x;   // "\\x01BGENI "\n'), [])

    def test_a_raw_string_is_not_scanned(self):
        self.assertEqual(hits('const char* r = R"(\\x01BGENI )";\n'), [])

    def test_an_unterminated_literal_reports_its_escape_and_stops(self):
        # the escape is there whatever the missing close quote: reported once, and the walk does not run on
        self.assertEqual(hits('const char* s = "\\x01BGENI \nconst char* t = "\\x02B";\n'),
                         [(1, 18, "\\x01B")])

    def test_the_line_and_column_are_the_escape_s(self):
        got = hits('int a;\nconst char* s = "ab\\x01B";\n')
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][0], 2)
        self.assertEqual(got[0][1], len('const char* s = "ab') + 1)

    def test_every_c_family_extension_is_scanned_and_python_is_not(self):
        with tempfile.TemporaryDirectory() as t:
            for ext in sorted(L.EXTS):
                write(t, "src/x" + ext, 'const char* s = "\\x01BGENI ";\n')
            write(t, "src/x.py", 's = "\\x01BGENI "\n')
            r = run_lint(t)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            for ext in sorted(L.EXTS):
                self.assertIn(os.path.join("src", "x" + ext) + ":", r.stdout, ext)
            self.assertNotIn("src/x.py", r.stdout)

    def test_the_build_folders_and_third_party_are_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "third_party/llama.cpp/ggml/src/x.cpp", 'const char* s = "\\x01BGENI ";\n')
            write(t, "scratch/build-cpu/x.cpp", 'const char* s = "\\x01BGENI ";\n')
            write(t, "build/x.cpp", 'const char* s = "\\x01BGENI ";\n')
            self.assertEqual(run_lint(t).returncode, 0)

    def test_the_cli_names_the_file_and_counts(self):
        with tempfile.TemporaryDirectory() as t:
            write(t, "engines/qfn/src/program/x.cpp", 'const char* s = "\\x01BGENI ";\n')
            r = run_lint(t)
            self.assertEqual(r.returncode, 1)
            self.assertIn(os.path.join("engines", "qfn", "src", "program", "x.cpp") + ":1:",
                          r.stdout)
            self.assertIn("1 offender", r.stdout)


if __name__ == "__main__":
    unittest.main()