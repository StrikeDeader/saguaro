"""tools/test_setup_quant_choices.py - the setup parser's --*-quant options (saguaro.py's main): every value the
docs and the code name is accepted, and one no doc names is refused.  Issue #7: --ds4-quant's choices were
list(DS4_QUANTS) + [DS4_ABL_ALIAS] without ERNIE's, so the documented '--ds4-quant ernie-m' (docs/ERNIE55.md's model
on saguaro-ds4, docs/MODELS.md, choose_ernie_quant, the --model help's own pointer) was refused at the parse, before
anything ran.  The parser is main()'s own, so the test runs it there and ends at --help: argparse validates a choice
as it meets it, so a refused value exits 2 at the parse and an accepted one prints the help and exits 0 - nothing
past the parse runs (no setup, no PC check, no GPU, no network).

    python -m unittest tools.test_setup_quant_choices -v
"""
from pathlib import Path
import contextlib
import io
import re
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402


def run_parser(argv):
    """main()'s parser over argv, ending at --help: (exit code, stdout, stderr).  stop_signals is patched - the test
    process keeps its own handlers."""
    assert "--help" in argv                      # (the parse ends there: nothing past it runs)
    out, err = io.StringIO(), io.StringIO()
    with patch.object(sys, "argv", ["saguaro.py", *argv]), patch.object(maya, "stop_signals"):
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = maya.main()
        except SystemExit as e:                  # (argparse: 0 for --help, 2 for a refused choice)
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def refused_choices(err):
    """The choices argparse lists in a refusal, as a set.  The message's shape moved across Python versions (3.12
    quotes the tokens, 3.13 lists them bare), so each token is unquoted."""
    m = re.search(r"invalid choice: .*\(choose from (.+)\)\s*$", err, re.M)
    assert m, err
    return {tok.strip().strip("'\"") for tok in m.group(1).split(",")}


class Ds4Quant(unittest.TestCase):
    """--ds4-quant: every value the docs and the code name - DeepSeek's sixteen, the abliterated alias and ERNIE's
    four (issue #7's fix)."""

    # docs/SETUP.md's --ds4-quant row and the option's own help (DS4_QUANTS's keys + DS4_ABL_ALIAS), and ERNIE's
    # four (docs/ERNIE55.md's model on saguaro-ds4, docs/MODELS.md's row, choose_ernie_quant's docstring)
    DOCUMENTED = ("gguf-q8", "gguf-q4", "maya-s", "maya-m", "maya-xs", "exl3", "exl3-3.5",
                  "abliterated-128g", "abliterated-256g", "gguf-iq1_s", "gguf-iq1_m", "gguf-iq2_xxs",
                  "gguf-q2_k_xl", "gguf-iq3_xxs", "gguf-iq3_s", "gguf-q3_k_xl", "abliterated",
                  "ernie-xs", "ernie-s", "ernie-m", "ernie")

    def test_every_documented_value_is_accepted(self):
        for v in self.DOCUMENTED:
            with self.subTest(v):
                rc, out, err = run_parser(["--ds4-quant", v, "--help"])
                self.assertEqual((rc, err), (0, ""))

    def test_the_issue_s_command_line_parses(self):
        """The reporter's line (issue #7), which stopped at the parse before the fix."""
        rc, out, err = run_parser(["--setup", "--model", maya.ERNIE, "--ds4-quant", "ernie-m", "--help"])
        self.assertEqual((rc, err), (0, ""))

    def test_a_value_no_doc_names_is_refused(self):
        for v in ("ernie-xl", "maya-l", "gguf", "q8", "abliterated-512g"):
            with self.subTest(v):
                rc, out, err = run_parser(["--ds4-quant", v, "--help"])
                self.assertEqual(rc, 2)
                self.assertIn("invalid choice", err)

    def test_the_refusal_lists_exactly_the_documented_values(self):
        """(the choices are the tables' own: a value the tables hold that the parser never takes is the issue's
        shape again, and a value no table holds is accepted for nothing)"""
        rc, out, err = run_parser(["--ds4-quant", "no-such-quant", "--help"])
        self.assertEqual(rc, 2)
        self.assertEqual(refused_choices(err), set(self.DOCUMENTED))
        self.assertEqual(set(self.DOCUMENTED),
                         set(maya.DS4_QUANTS) | {maya.DS4_ABL_ALIAS} | set(maya.ERNIE_QUANTS) | {maya.ERNIE_ALIAS})


class OtherQuantOptions(unittest.TestCase):
    """The other --*-quant options, checked the same way: every documented value is in the choices and a bogus one
    is refused; --qwen4-quant takes any quant's name by design (no choices at all)."""

    MM3 = ("exl3", "maya-xs", "maya-s", "gguf-xs", "gguf-s")              # (docs/SETUP.md's --mm3-quant row)
    IK2 = ("ud-q4_k_xl", "strata-sq-20", "strata-sq-15", "strata-sq-10")   # (docs/SETUP.md's --ik2-quant row)
    HY4 = ("maya-s", "maya-xs", "maya-m", "maya-l")                        # (docs/SETUP.md's --hy4-quant row)

    def test_mm3(self):
        for v in self.MM3:
            with self.subTest(v):
                rc, out, err = run_parser(["--mm3-quant", v, "--help"])
                self.assertEqual((rc, err), (0, ""))
        rc, out, err = run_parser(["--mm3-quant", "maya-l", "--help"])
        self.assertEqual((rc, refused_choices(err)), (2, set(self.MM3)))

    def test_ik2(self):
        for v in self.IK2:
            with self.subTest(v):
                rc, out, err = run_parser(["--ik2-quant", v, "--help"])
                self.assertEqual((rc, err), (0, ""))
        rc, out, err = run_parser(["--ik2-quant", "strata-sq-99", "--help"])
        self.assertEqual((rc, refused_choices(err)), (2, set(self.IK2)))

    def test_hy4(self):
        for v in self.HY4:
            with self.subTest(v):
                rc, out, err = run_parser(["--hy4-quant", v, "--help"])
                self.assertEqual((rc, err), (0, ""))
        rc, out, err = run_parser(["--hy4-quant", "maya-xl", "--help"])
        self.assertEqual((rc, refused_choices(err)), (2, set(self.HY4)))

    def test_qwen4_takes_any_name(self):
        """--qwen4-quant has no choices by design (docs/SETUP.md: a quant's name - any of unsloth's - or q1 ... q8)."""
        for v in ("UD-Q5_K_XL", "q4", "Q8_0"):
            with self.subTest(v):
                rc, out, err = run_parser(["--qwen4-quant", v, "--help"])
                self.assertEqual((rc, err), (0, ""))


if __name__ == "__main__":
    unittest.main()
