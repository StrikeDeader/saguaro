#!/usr/bin/env python3
"""tools/card_tests/test_batch_stamp.py - a resumable card batch's identity and the no-stale-resume rule
(PLAN-g1-no-stale-resume), CPU only: no server, no card, no GPU.  Run:
python -m unittest tools.card_tests.test_batch_stamp -v

The 12-22 incident this pins: tools/p3_exit.py's G1 check resumed /opt/llm/.cache/saguaro-p3-exit/g1/runs.jsonl
holding arm A's five 12-19 runs - beta.10, before the PSI fix 594668d2b - so beta.16 was judged FAIL on numbers
that were not its own.  A resume that cannot tell whose runs it is looking at is not a resume.

Pinned here, on a temp folder under scratch/ (never the system temp, never the tree):
  * the three figures - the checkout's git-tree hash, the config's sha256 and the engine build's stamp record -
    and each one's UNKNOWN ("") when it cannot be read;
  * why_stale: a line with no stamp, a line of another tree / config / build, and --fresh's "every line", are
    all set aside; a line of this batch's own tree, config and build is not; an unreadable tree stamp vouches
    for no recorded run at all;
  * split_runs: the kept lines stay in runs.jsonl, the stale ones and their run folders move under
    <out>/stale/<time>/, --dry moves nothing, and a missing runs.jsonl is a fresh batch, not an error;
  * resume_note's two words - "resumed N runs from this tree" and "fresh" - which are what the report prints;
  * the CLI's stamp and split subcommands, including --run-dir's template and --fresh.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_stamp as BS   # noqa: E402


def scratch_root() -> str:
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    here = Path(__file__).resolve().parent
    scratch = here.parent.parent / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def line(arm="A", run=1, stamp=None, **extra) -> str:
    d = {"arm": arm, "run": run, "probes": []}
    if stamp is not None:
        d["stamp"] = stamp
    d.update(extra)
    return json.dumps(d)


class Figures(unittest.TestCase):
    def setUp(self):
        self.dir = Path(scratch_root()) / ("batch-stamp-%d" % os.getpid())
        self.dir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_tree_stamp_is_a_git_tree_hash_or_unknown(self):
        t = BS.tree_stamp()
        self.assertTrue(t == "" or (len(t) == 40 and all(c in "0123456789abcdef" for c in t)), t)

    def test_config_sha_is_the_files_first_16(self):
        import hashlib
        p = self.dir / "c.json"
        p.write_text('{"gpu": [1]}', encoding="utf-8")
        self.assertEqual(BS.config_sha(p), hashlib.sha256(b'{"gpu": [1]}').hexdigest()[:16])

    def test_a_config_that_is_not_there_is_unknown_not_an_error(self):
        self.assertEqual(BS.config_sha(self.dir / "nope.json"), "")
        self.assertEqual(BS.config_sha(None), "")

    def test_build_id_reads_the_stamp_record_beside_the_engine(self):
        build = self.dir / "build"
        (build / "qfn").mkdir(parents=True)
        exe = build / "qfn" / "saguaro-qfn"
        exe.write_text("#!/bin/sh\n", encoding="utf-8")
        (build / "saguaro-qfn.stamp").write_text(
            json.dumps({"format": "saguaro-engine-stamp-v1", "target": "saguaro-qfn", "stamp": "ab" * 16}),
            encoding="utf-8")
        self.assertEqual(BS.build_id({"exe": str(exe)}), "ab" * 6)

    def test_no_stamp_record_is_unknown_and_matches_unknown(self):
        exe = self.dir / "build" / "qfn" / "saguaro-qfn"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("#!/bin/sh\n", encoding="utf-8")
        self.assertEqual(BS.build_id({"exe": str(exe)}), "")
        self.assertTrue(BS.same_stamp({"tree": "t", "config": "c", "build": ""},
                                      {"tree": "t", "config": "c", "build": ""}))
        self.assertFalse(BS.same_stamp({"tree": "t", "config": "c", "build": "ab" * 6},
                                       {"tree": "t", "config": "c", "build": ""}))

    def test_resolve_exe_follows_saguaro_test_exe(self):
        old = os.environ.get("SAGUARO_TEST_EXE")
        (self.dir / "testbuild").mkdir()
        os.environ["SAGUARO_TEST_EXE"] = str(self.dir / "testbuild")
        try:
            self.assertEqual(BS.resolve_exe({"exe": "/opt/llm/saguaro-beta/bin/saguaro-qfn"}),
                             str(self.dir / "testbuild" / "saguaro-qfn"))
            os.environ["SAGUARO_TEST_EXE"] = str(self.dir / "one" / "saguaro-qfn")
            self.assertEqual(BS.resolve_exe({"exe": "/x/saguaro-qfn"}), str(self.dir / "one" / "saguaro-qfn"))
        finally:
            if old is None:
                os.environ.pop("SAGUARO_TEST_EXE", None)
            else:
                os.environ["SAGUARO_TEST_EXE"] = old
        self.assertEqual(BS.resolve_exe({"exe": "/x/saguaro-qfn"}), "/x/saguaro-qfn")

    def test_batch_stamp_carries_the_three(self):
        p = self.dir / "c.json"
        p.write_text('{"gpu": [1], "exe": "/x/saguaro-qfn"}', encoding="utf-8")
        st = BS.batch_stamp(p, {"exe": "/x/saguaro-qfn"})
        self.assertEqual(sorted(st), ["build", "config", "tree"])
        self.assertEqual(st["config"], BS.config_sha(p))


class WhyStale(unittest.TestCase):
    ST = {"tree": "t" * 40, "config": "c" * 16, "build": "b" * 12}

    def test_its_own_line_is_not_stale(self):
        self.assertEqual(BS.why_stale({"stamp": dict(self.ST)}, self.ST), "")

    def test_a_line_with_no_stamp_is_stale(self):
        self.assertIn("recorded no identity", BS.why_stale({"arm": "A"}, self.ST))

    def test_each_figure_on_its_own(self):
        for key in ("tree", "config", "build"):
            other = dict(self.ST, **{key: "z" * 12})
            why = BS.why_stale({"stamp": other}, self.ST)
            self.assertIn(key, why, key)
            self.assertNotIn("recorded no identity", why)

    def test_fresh_sets_every_line_aside(self):
        self.assertIn("fresh", BS.why_stale({"stamp": dict(self.ST)}, self.ST, fresh=True))

    def test_an_unreadable_tree_stamp_vouches_for_nothing(self):
        why = BS.why_stale({"stamp": dict(self.ST)}, {"tree": "", "config": "c" * 16, "build": ""})
        self.assertIn("tree stamp cannot be computed", why)

    def test_stamp_text_names_the_three(self):
        text = BS.stamp_text(self.ST)
        for word in ("tree", "config", "build"):
            self.assertIn(word, text)
        self.assertIn("-", BS.stamp_text({"tree": "", "config": "", "build": ""}))


class SplitRuns(unittest.TestCase):
    def setUp(self):
        self.dir = Path(scratch_root()) / ("batch-stamp-split-%d" % os.getpid())
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.st = {"tree": "t" * 40, "config": "c" * 16, "build": "b" * 12}
        self.runs = self.dir / "runs.jsonl"

    def write(self, *lines):
        self.runs.write_text("".join(l + "\n" for l in lines), encoding="utf-8")

    def run_dir(self, ln):
        return self.dir / ("arm%s-run%s" % (ln.get("arm"), ln.get("run")))

    def test_no_file_is_a_fresh_batch(self):
        info = BS.split_runs(self.runs, self.st)
        self.assertEqual((info["total"], info["kept"], info["moved"]), (0, 0, 0))
        self.assertFalse(self.runs.exists())

    def test_its_own_lines_stay_and_the_others_move(self):
        self.write(line("A", 1, self.st), line("A", 2, dict(self.st, tree="z" * 40)),
                   line("A", 3), line("B", 1, dict(self.st, config="f" * 16)))
        for a, i in (("A", 1), ("A", 2), ("A", 3), ("B", 1)):
            self.run_dir({"arm": a, "run": i}).mkdir()
        info = BS.split_runs(self.runs, self.st, run_dir=self.run_dir)
        self.assertEqual((info["total"], info["kept"], info["moved"]), (4, 1, 3))
        self.assertEqual(len(self.runs.read_text().splitlines()), 1)
        self.assertIn('"arm": "A"', self.runs.read_text())
        aside = Path(info["aside"])
        self.assertTrue(aside.is_dir())
        self.assertEqual(len((aside / "runs.jsonl").read_text().splitlines()), 3)
        self.assertEqual(sorted(p.name for p in aside.iterdir() if p.is_dir()),
                         ["armA-run2", "armA-run3", "armB-run1"])
        self.assertFalse(self.run_dir({"arm": "A", "run": 2}).exists())
        self.assertTrue(self.run_dir({"arm": "A", "run": 1}).is_dir())

    def test_dry_moves_nothing(self):
        self.write(line("A", 1, self.st), line("A", 2, dict(self.st, tree="z" * 40)))
        self.run_dir({"arm": "A", "run": 2}).mkdir()
        info = BS.split_runs(self.runs, self.st, apply=False, run_dir=self.run_dir)
        self.assertEqual((info["kept"], info["moved"]), (1, 1))
        self.assertIsNone(info["aside"])
        self.assertEqual(len(self.runs.read_text().splitlines()), 2)
        self.assertTrue(self.run_dir({"arm": "A", "run": 2}).exists())

    def test_fresh_moves_every_line(self):
        self.write(line("A", 1, self.st), line("A", 2, self.st))
        info = BS.split_runs(self.runs, self.st, fresh=True, run_dir=self.run_dir)
        self.assertEqual((info["kept"], info["moved"]), (0, 2))
        self.assertEqual(self.runs.read_text(), "")
        self.assertEqual(len(Path(info["aside"], "runs.jsonl").read_text().splitlines()), 2)

    def test_a_half_written_line_is_set_aside_not_kept(self):
        self.write(line("A", 1, self.st), "{oops")
        info = BS.split_runs(self.runs, self.st)
        self.assertEqual((info["kept"], info["moved"]), (1, 1))
        self.assertIn("not JSON", " ".join(info["reasons"]))

    def test_two_resumes_do_not_overwrite_each_other(self):
        self.write(line("A", 1, dict(self.st, tree="z" * 40)))
        first = BS.split_runs(self.runs, self.st)["aside"]
        self.write(line("A", 1, dict(self.st, tree="y" * 40)))
        second = BS.split_runs(self.runs, self.st)["aside"]
        self.assertNotEqual(first, second)
        self.assertTrue(Path(first, "runs.jsonl").is_file())
        self.assertTrue(Path(second, "runs.jsonl").is_file())


class ResumeNote(unittest.TestCase):
    ST = {"tree": "t" * 40, "config": "c" * 16, "build": "b" * 12}

    def test_the_two_words_the_report_must_say(self):
        info = {"total": 5, "kept": 5, "moved": 0, "aside": None}
        self.assertIn("resumed 5 run(s) from this tree", BS.resume_note(info, self.ST))
        info = {"total": 5, "kept": 0, "moved": 5, "aside": "/x/stale/1"}
        self.assertIn("fresh", BS.resume_note(info, self.ST))
        self.assertIn("/x/stale/1", BS.resume_note(info, self.ST))
        info = {"total": 0, "kept": 0, "moved": 0, "aside": None}
        self.assertIn("fresh", BS.resume_note(info, self.ST))

    def test_a_dry_run_says_it_moved_nothing(self):
        info = {"total": 2, "kept": 0, "moved": 2, "aside": None}
        self.assertIn("dry run moves nothing", BS.resume_note(info, self.ST))

    def test_a_partial_resume_says_both(self):
        info = {"total": 3, "kept": 1, "moved": 2, "aside": "/x/stale/1"}
        note = BS.resume_note(info, self.ST)
        self.assertIn("resumed 1 run(s) from this tree", note)
        self.assertIn("2 from another tree", note)


class Cli(unittest.TestCase):
    def setUp(self):
        self.dir = Path(scratch_root()) / ("batch-stamp-cli-%d" % os.getpid())
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.cfg = self.dir / "c.json"
        self.cfg.write_text('{"gpu": [1], "exe": "/x/saguaro-qfn"}', encoding="utf-8")

    def run_main(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = BS.main(argv)
        return rc, buf.getvalue()

    def test_stamp_prints_the_identity(self):
        rc, out = self.run_main(["stamp", "--config", str(self.cfg)])
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual(sorted(doc), ["build", "config", "tree"])
        self.assertEqual(doc["config"], BS.config_sha(self.cfg))

    def test_stamp_of_a_config_that_is_not_there_refuses(self):
        rc, out = self.run_main(["stamp", "--config", str(self.dir / "nope.json")])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read the config", json.loads(out)["error"])

    def test_split_moves_and_reports(self):
        st = BS.batch_stamp(self.cfg, {"exe": "/x/saguaro-qfn"})
        runs = self.dir / "runs.jsonl"
        runs.write_text(line("A", 1, st) + "\n" + line("A", 2, dict(st, tree="z" * 40)) + "\n", encoding="utf-8")
        (self.dir / "armA-run2").mkdir()
        rc, out = self.run_main(["split", "--runs", str(runs), "--config", str(self.cfg),
                                 "--run-dir", "arm{arm}-run{run}"])
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual((doc["kept"], doc["moved"]), (1, 1))
        self.assertIn("resumed 1 run(s) from this tree", doc["note"])
        self.assertTrue((Path(doc["aside"]) / "armA-run2").is_dir())

    def test_split_dry_writes_nothing(self):
        runs = self.dir / "runs.jsonl"
        runs.write_text(line("A", 1, {"tree": "z" * 40}) + "\n", encoding="utf-8")
        rc, out = self.run_main(["split", "--runs", str(runs), "--config", str(self.cfg), "--dry"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(runs.read_text().splitlines()), 1)
        self.assertIn("dry run moves nothing", json.loads(out)["note"])

    def test_a_run_dir_template_field_the_line_has_not_is_skipped(self):
        runs = self.dir / "runs.jsonl"
        runs.write_text(line("A", 1, {"tree": "z" * 40}) + "\n", encoding="utf-8")
        rc, out = self.run_main(["split", "--runs", str(runs), "--config", str(self.cfg),
                                 "--run-dir", "nope{nothing}"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["dirs"], [])


if __name__ == "__main__":
    unittest.main()