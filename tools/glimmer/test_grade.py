"""GL0.1b-bar: the manager's 12-20 ruling as code - grade(seam, kernel_out), the helper later GL0 kernels call.

grade(seam, kernel_out) = PASS iff rel(kernel_out, golden[seam]) <= REAL_BARS["real"] (4.5e-2) AND rel <=
GRADE_REF_SLACK (1.2) x ref.py's rel on that seam. grade_pass is the rule (both conditions, inclusive); grade is
the helper - it reads the stem's golden seam (sha256-verified against the manifest), takes ref.py's rel (the
measured floor) from ref_rels or computes it from the manifest's slice, and applies grade_pass.

CPU only: every test runs on a synthetic goldens dir under a temp dir with ref.py's rels injected - no /opt/llm,
no real slice, no real goldens, no GPU. The real-slice end-to-end path (grade against the goldens + slice under
/opt/llm, and _ref_floor's ref.py forward) is the manager's - this worktree has neither, exactly as for
check-real.

  python3 tools/glimmer/test_grade.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import goldens, gld, tiny  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch"          # temp goldens dirs live here, never /tmp (worktree-only rule)


def make_goldens_dir(d: pathlib.Path, seams: dict, stems: tuple = ("real-8",), toks=None) -> pathlib.Path:
    """A minimal goldens-shaped dir: manifest.json + one golden gld per stem (tokens + llama.<seam>) + the tokens
    files. The manifest's slice/slice_sha256 are placeholders - these tests inject ref_rels, so grade() never
    loads a slice. Returns d."""
    d.mkdir(parents=True, exist_ok=True)
    toks = toks if toks is not None else [1, 2, 3, 4, 5, 6, 7, 8]
    runs = {}
    for stem in stems:
        recs = {"tokens": np.asarray(toks, np.int32)}
        recs.update({f"llama.{name}": np.asarray(a, np.float32) for name, a in seams.items()})
        gp = gld.write(d / f"{stem}.gld", recs)
        tf = d / f"tokens-{stem}.txt"
        tf.write_text("".join(f"{t}\n" for t in toks))
        runs[stem] = {"golden": gp.name, "golden_sha256": tiny.sha256(gp), "tokens_file": tf.name}
    man = {"slice": "unused-slice.gguf", "slice_sha256": "unused", "runs": runs}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return d


class GradeRule(unittest.TestCase):
    """grade_pass: the two-condition ruling, both arms + the inclusive boundaries."""

    def test_pass_arm(self):
        # rel under both conditions: <= 4.5e-2 and <= 1.2 x ref_rel
        self.assertTrue(goldens.grade_pass(1e-3, 1e-2))
        self.assertTrue(goldens.grade_pass(0.0, 0.0))          # a bit-exact kernel on a bit-equal seam
        self.assertTrue(goldens.grade_pass(2e-2, 2e-2))        # rel == ref_rel, well under the bar

    def test_fail_by_the_bar(self):
        # rel over REAL_BARS even though it is under 1.2 x ref_rel -> FAIL (the absolute bar binds)
        self.assertFalse(goldens.grade_pass(5e-2, 1e-1))       # 5e-2 > 4.5e-2 (and 5e-2 <= 0.12)
        self.assertFalse(goldens.grade_pass(4.5e-2 + 1e-9, 1.0))
        self.assertFalse(goldens.grade_pass(float("inf"), 1.0))

    def test_fail_by_the_slack(self):
        # rel under the bar but over 1.2 x ref_rel -> FAIL (ref.py is tighter, so the kernel must be too)
        self.assertFalse(goldens.grade_pass(2e-2, 1e-2))       # 2e-2 <= 4.5e-2 but 2e-2 > 1.2e-2
        self.assertFalse(goldens.grade_pass(1e-2, 1e-9))       # ref_rel ~ 0: only a bit-exact kernel passes
        self.assertFalse(goldens.grade_pass(1e-3, 0.0))

    def test_boundaries_are_inclusive(self):
        bar = goldens.REAL_BARS["real"]
        self.assertEqual(bar, 4.5e-2)
        self.assertEqual(goldens.GRADE_REF_SLACK, 1.2)
        # rel exactly at the bar, ref_rel loose (condition 2 clearly holds) -> PASS: condition 1 is inclusive (<=)
        self.assertTrue(goldens.grade_pass(bar, bar))               # 0.045 <= 0.045 and 0.045 <= 1.2*0.045 = 0.054
        # rel exactly at 1.2 x ref_rel (the same product), under the bar -> PASS: condition 2 is inclusive (<=)
        self.assertTrue(goldens.grade_pass(goldens.GRADE_REF_SLACK * 1e-2, 1e-2))
        # one ulp past the bar -> FAIL; one ulp past 1.2 x ref_rel -> FAIL
        self.assertFalse(goldens.grade_pass(np.nextafter(bar, np.inf), 1.0))
        self.assertFalse(goldens.grade_pass(np.nextafter(goldens.GRADE_REF_SLACK * 1e-2, np.inf), 1e-2))


class GradeAgainstAGolden(unittest.TestCase):
    """grade(): the helper's plumbing on a synthetic golden - rel against the golden, both arms, stem choice,
    and the error paths. ref_rels injected, so no slice is ever loaded."""

    def setUp(self):
        SCRATCH.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=str(SCRATCH))
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pass_and_fail_arms_against_the_golden(self):
        # golden seam: all-ones, max|golden| = 1, so rel == max|kernel - golden|
        make_goldens_dir(self.d, {"attn_norm-0": np.ones(8, np.float32)})
        g = lambda out, ref: goldens.grade("attn_norm-0", out, goldens_dir=self.d, ref_rels={"attn_norm-0": ref})
        # exact -> rel 0 -> PASS for any ref_rel
        self.assertTrue(g(np.ones(8, np.float32), 1e-2))
        # off by 2e-2 -> rel 2e-2: under the bar but over 1.2 x 1e-2 -> FAIL by the slack
        off = np.ones(8, np.float32); off[0] += np.float32(2e-2)
        self.assertFalse(g(off, 1e-2))
        # same kernel, ref_rel loose enough (2e-2 <= 1.2 x 2e-2) -> PASS
        self.assertTrue(g(off, 2e-2))
        # off by 5e-2 -> rel 5e-2 > the bar -> FAIL by the bar whatever ref_rel is
        off2 = np.ones(8, np.float32); off2[0] += np.float32(5e-2)
        self.assertFalse(g(off2, 1e-1))

    def test_rel_denominator_is_the_golden(self):
        # golden max 3 (not 1): a 0.06 absolute offset is rel 0.02, not 0.06 - the denominator is max|golden|
        make_goldens_dir(self.d, {"s": np.full(8, 3.0, np.float32)})
        out = np.full(8, 3.0, np.float32); out[0] += np.float32(6e-2)   # max|diff| 0.06, rel 0.06/3 = 0.02
        # rel 0.02: FAIL by the slack against ref 1e-2, PASS against ref 2e-2 (0.02 <= 1.2 x 2e-2)
        self.assertFalse(goldens.grade("s", out, goldens_dir=self.d, ref_rels={"s": 1e-2}))
        self.assertTrue(goldens.grade("s", out, goldens_dir=self.d, ref_rels={"s": 2e-2}))

    def test_single_stem_is_optional(self):
        make_goldens_dir(self.d, {"s": np.ones(4, np.float32)}, stems=("real-8",))
        # one real-* stem: grade(seam, out) needs no stem=
        self.assertTrue(goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d, ref_rels={"s": 1e-2}))

    def test_multiple_stems_require_a_stem(self):
        make_goldens_dir(self.d, {"s": np.ones(4, np.float32)}, stems=("real-8", "real-16"))
        with self.assertRaises(RuntimeError) as c:
            goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d, ref_rels={"s": 1e-2})
        self.assertIn("stem required", str(c.exception))
        # with stem= it works, picking that stem's golden
        self.assertTrue(goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d,
                                      stem="real-16", ref_rels={"s": 1e-2}))
        with self.assertRaises(RuntimeError):
            goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d, stem="real-99", ref_rels={"s": 1e-2})

    def test_missing_seam_raises(self):
        make_goldens_dir(self.d, {"s": np.ones(4, np.float32)})
        with self.assertRaises(RuntimeError) as c:
            goldens.grade("nope", np.ones(4, np.float32), goldens_dir=self.d, ref_rels={"nope": 1e-2})
        self.assertIn("no seam nope", str(c.exception))

    def test_golden_sha_mismatch_raises(self):
        make_goldens_dir(self.d, {"s": np.ones(4, np.float32)})
        man = json.loads((self.d / "manifest.json").read_text())
        man["runs"]["real-8"]["golden_sha256"] = "0" * 64
        (self.d / "manifest.json").write_text(json.dumps(man))
        with self.assertRaises(RuntimeError) as c:
            goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d, ref_rels={"s": 1e-2})
        self.assertIn("sha256", str(c.exception))

    def test_ref_rels_missing_the_seam_raises(self):
        make_goldens_dir(self.d, {"s": np.ones(4, np.float32)})
        with self.assertRaises(RuntimeError) as c:
            goldens.grade("s", np.ones(4, np.float32), goldens_dir=self.d, ref_rels={})
        self.assertIn("no entry for s", str(c.exception))

    def test_default_goldens_dir_resolution(self):
        # grade(goldens_dir=None) resolves through real_goldens_dir(): primary, else fallback, else raises.
        # Monkeypatched to scratch dirs (distinct seams) so nothing touches /opt/llm and primary-wins is proven.
        prim, fb = goldens.REAL_GOLDENS, goldens.REAL_GOLDENS_FALLBACK
        try:
            goldens.REAL_GOLDENS = self.d / "no-primary"
            goldens.REAL_GOLDENS_FALLBACK = self.d / "no-fallback"
            with self.assertRaises(FileNotFoundError):
                goldens.grade("s", np.ones(4, np.float32), ref_rels={"s": 1e-2})
            # the fallback is used when the primary has no manifest: it carries "fb_only"
            make_goldens_dir(self.d / "fb", {"fb_only": np.ones(4, np.float32)})
            goldens.REAL_GOLDENS_FALLBACK = self.d / "fb"
            self.assertTrue(goldens.grade("fb_only", np.ones(4, np.float32), ref_rels={"fb_only": 1e-2}))
            # the primary wins once it has a manifest: it carries "prim_only", so "fb_only" no longer resolves
            make_goldens_dir(self.d / "prim", {"prim_only": np.ones(4, np.float32)})
            goldens.REAL_GOLDENS = self.d / "prim"
            self.assertTrue(goldens.grade("prim_only", np.ones(4, np.float32), ref_rels={"prim_only": 1e-2}))
            with self.assertRaises(RuntimeError):
                goldens.grade("fb_only", np.ones(4, np.float32), ref_rels={"fb_only": 1e-2})
        finally:
            goldens.REAL_GOLDENS, goldens.REAL_GOLDENS_FALLBACK = prim, fb


if __name__ == "__main__":
    unittest.main()