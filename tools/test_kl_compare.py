"""tools/test_kl_compare.py - tools/qfn/kl.py's compare, on fixture directories (no engine, no GPU, no
model): the partial-reference warning (NITS-141 A2 - bf16_ref.py marks meta.json "partial": true from the
start of a reference run and clears it only at the end, so a crashed reference compares silently unless
compare says so) and the skipped-prompt count (NITS-141 kl-qwen4-fix 1 - a prompt marked failed in a
meta.json simply did not get compared; the summary now counts the skips).  The fixtures are the engine's
own logpos.tsv shape (verify.cpp's window_logprobs): position, target, the target's log-probability, the
top token and its log-probability, whether they agree, the extra token's, the target's without the extra's
mass, then the top-k `id:logprob` columns.  Temp files stay under scratch/.

    python -m unittest tools.test_kl_compare -v
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "qfn")]
import kl  # noqa: E402  (tools/qfn/kl.py: the KL runner's compare)

SCRATCH = ROOT / "scratch"

ROW = "0\t5\t-0.5\t5\t-0.5\t1\t-9.0\t-0.4\t5:-0.5\t3:-1.5"   # one scored position, top-2 in the tail columns


def workdir() -> tempfile.TemporaryDirectory:
    """A temp folder under scratch/ (this run's temp files stay in the worktree)."""
    SCRATCH.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=str(SCRATCH))


def write_run(folder, prompts, extra_meta=None):
    """A kl.py run directory: meta.json + logpos.tsv holding ROW (the fixture's one position).  No first.<k>
    files - compare then skips the full-vocab column, and the test needs no numpy."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"prompts": prompts}
    meta.update(extra_meta or {})
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "logpos.tsv").write_text(ROW + "\n", encoding="utf-8")
    return d


def scored(name):
    return {"name": name, "first_line": 0, "end_line": 1, "first": "first.0"}


class A:
    def __init__(self, ref, runs):
        self.ref, self.runs = str(ref), [str(r) for r in runs]
        self.prompts = False
        self.json = None
        self.floor = None
        self.record = None


class PartialReference(unittest.TestCase):
    """A2: a reference whose meta.json still carries "partial": true (bf16_ref.py's crash marker) must be
    called out - its scores and ranking cover only the prompts it holds."""

    def test_a_partial_reference_prints_a_warning(self):
        with workdir() as t:
            ref = write_run(Path(t) / "ref", [scored("p1")], {"bf16_reference": True, "partial": True})
            run = write_run(Path(t) / "run", [scored("p1")])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = kl.cmd_compare(A(ref, [run]))
            self.assertEqual(rc, 0)
            self.assertIn("marked partial", buf.getvalue())
            self.assertIn("did not finish", buf.getvalue())

    def test_a_finished_reference_prints_no_warning(self):
        with workdir() as t:
            ref = write_run(Path(t) / "ref", [scored("p1")], {"bf16_reference": True})
            run = write_run(Path(t) / "run", [scored("p1")])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = kl.cmd_compare(A(ref, [run]))
            self.assertEqual(rc, 0)
            self.assertNotIn("WARNING", buf.getvalue())


class SkippedPromptsCounted(unittest.TestCase):
    """kl-qwen4-fix 1: a prompt that did not get compared is counted in the summary, with its reason -
    failed in the run, failed in the reference, or not carried by the run (--only)."""

    def compare_one(self, ref_prompts, run_prompts, extra_run=None, extra_ref=None):
        with workdir() as t:
            ref = write_run(Path(t) / "ref", ref_prompts, extra_ref)
            run = write_run(Path(t) / "run", run_prompts, extra_run)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = kl.cmd_compare(A(ref, [run]))
            self.assertEqual(rc, 0)
            return buf.getvalue()

    def test_a_prompt_that_failed_in_the_run_is_counted(self):
        out = self.compare_one([scored("p1"), scored("p2")],
                               [scored("p1"), {"name": "p2", "error": "the engine answered 'ERR x'"}])
        self.assertIn("1 of 2 reference prompts not scored", out)
        self.assertIn("failed in the run: p2", out)

    def test_a_prompt_the_run_did_not_carry_is_counted(self):
        out = self.compare_one([scored("p1"), scored("p2")], [scored("p1")])
        self.assertIn("1 of 2 reference prompts not scored", out)
        self.assertIn("not carried by the run: p2", out)

    def test_a_prompt_that_failed_in_the_reference_is_counted(self):
        out = self.compare_one([scored("p1"), {"name": "p2", "error": "boom"}], [scored("p1")])
        self.assertIn("1 of 2 reference prompts not scored", out)
        self.assertIn("failed in the reference: p2", out)

    def test_a_full_run_counts_nothing(self):
        out = self.compare_one([scored("p1"), scored("p2")], [scored("p1"), scored("p2")])
        self.assertNotIn("not scored", out)


if __name__ == "__main__":
    unittest.main()