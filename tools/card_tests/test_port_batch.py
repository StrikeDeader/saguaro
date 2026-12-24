#!/usr/bin/env python3
"""tools/card_tests/test_port_batch.py - the port batch's plan/table logic, CPU only: no server, no card,
no GPU.  Run: python -m unittest tools.card_tests.test_port_batch -v (or the module alone from
tools/card_tests/).

Two halves:

  * a SYNTHETIC repo built under the worktree's git-ignored scratch/ (the house _scratch_root rule): the
    branch listing, the verdict parsing (MERGE / MERGE-WITH-NITS / a FIX-REPORT turning FIX-FIRST into
    FIXED, a bare FIX-FIRST staying BLOCKED / UNREVIEWED / NO-REPORT), the switch detection (getenv and
    the env-helper spellings, saguaro_env's prefixed form, the cmake option, and the report-text
    exclusion - a REPORT quoting an env is not a switch), the code-file filter, the chained merge (the
    clean merge carrying both changes, a code-file conflict BLOCKING, a report/review-only conflict
    merging as MERGED-META, --strict stopping), the export, and the guards.
  * the REAL repo (this worktree, at its own branches): the collection over the 38 q1-port branches -
    the known verdicts, switches and host classes (maya-1166's SAGUARO_GLM_LOOKUP, ds4-decode-graphs's
    SAGUARO_DS4_GRAPHS through saguaro_env's prefix form, basalt-gate-expf's cmake option, basalt-sizing
    as a no-code port whose report names envs the port never touched, maya-941-metal's mac class from
    its run.sh, poly-hip-gdn-scan's amd-only section, the curated hip-int8-prefill), the family split
    (glm vs qfn vs grades-all), and the dry-run main() printing the plan and running nothing.

Plus the pure logic the rows are graded with: the interleaved arms, the exactness modes, the POS/NEU/NEG
band, the DONE-line parse, the arm figures, the row rendering and the results-file replace/append.
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import port_batch as pb   # noqa: E402

REAL_REPO = Path(__file__).resolve().parents[2]


def _scratch_root():
    """Temp files stay under the worktree's git-ignored scratch/ (the run rules), never the system temp."""
    here = Path(__file__).resolve().parent
    scratch = here.parent.parent / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


def git(dir_, *args, check=True):
    r = subprocess.run(["git", "-C", str(dir_)] + list(args), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(f"git {args} failed: {r.stderr}")
    return r.stdout


class SyntheticRepo(unittest.TestCase):
    """A tiny repo under scratch/ with hand-built port branches."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="pb-test-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.dir, True)
        git(self.dir, "init", "-q", "-b", "main")
        git(self.dir, "config", "user.email", "batch@test")
        git(self.dir, "config", "user.name", "batch test")
        (self.dir / "a.txt").write_text("one\n", encoding="utf-8")
        (self.dir / "README.md").write_text("base\n", encoding="utf-8")
        git(self.dir, "add", "-A")
        git(self.dir, "commit", "-qm", "base")
        self.base = git(self.dir, "rev-parse", "HEAD").strip()


def mkport(repo_dir, task, files, base=None):
    """A saguaro/q1-port-<task> branch off `base` (default the repo's main tip) carrying `files`."""
    base = base or git(repo_dir, "rev-parse", "main").strip()
    git(repo_dir, "branch", f"saguaro/q1-port-{task}", base)
    git(repo_dir, "checkout", "-q", f"saguaro/q1-port-{task}")
    for path, text in files.items():
        p = repo_dir / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    git(repo_dir, "add", "-A")
    git(repo_dir, "commit", "-qm", f"port-{task}")
    git(repo_dir, "checkout", "-q", "main")


class TestListing(SyntheticRepo):
    def test_lists_port_branches_only_and_not_the_card_batch(self):
        mkport(self.dir, "alpha", {"a.txt": "alpha\n"})
        mkport(self.dir, "beta", {"a.txt": "beta\n"})
        git(self.dir, "branch", "saguaro/q1-port-card-batch", "main")
        git(self.dir, "branch", "saguaro/dev", "main")
        got = pb.list_ports(self.dir)
        self.assertEqual(got, ["saguaro/q1-port-alpha", "saguaro/q1-port-beta"])

    def test_task_of(self):
        self.assertEqual(pb.task_of("saguaro/q1-port-hy4-lend"), "hy4-lend")


class TestVerdict(SyntheticRepo):
    def _verdict(self, task, files, review=None):
        mkport(self.dir, task, files)
        branch = f"saguaro/q1-port-{task}"
        if review is not None:
            git(self.dir, "checkout", "-q", branch)
            (self.dir / "REVIEW-RESULT.md").write_text(review, encoding="utf-8")
            git(self.dir, "add", "-A")
            git(self.dir, "commit", "-qm", "review")
            git(self.dir, "checkout", "-q", "main")
        return pb.parse_verdict(self.dir, branch)

    def test_merge_with_nits_and_merge(self):
        self.assertEqual(self._verdict("m1", {"a.txt": "1\n"}, "**VERDICT: MERGE-WITH-NITS** over x"),
                         "MERGE-WITH-NITS")
        self.assertEqual(self._verdict("m2", {"a.txt": "2\n"}, "VERDICT: MERGE"), "MERGE")

    def test_fix_first_with_fix_report_is_fixed_and_alone_is_blocked(self):
        mkport(self.dir, "f1", {"a.txt": "1\n"})
        branch = "saguaro/q1-port-f1"
        git(self.dir, "checkout", "-q", branch)
        (self.dir / "REVIEW-RESULT.md").write_text("VERDICT: FIX-FIRST - one blocker\n", encoding="utf-8")
        (self.dir / "FIX-REPORT.md").write_text("Fixed.\n", encoding="utf-8")
        git(self.dir, "add", "-A")
        git(self.dir, "commit", "-qm", "fix")
        git(self.dir, "checkout", "-q", "main")
        self.assertEqual(pb.parse_verdict(self.dir, branch), "FIXED")
        self.assertEqual(self._verdict("f2", {"a.txt": "2\n"}, "VERDICT: FIX-FIRST\n"), "BLOCKED")

    def test_unreviewed_and_no_report(self):
        self.assertEqual(self._verdict("u1", {"REPORT-port-u1.md": "r\n"}), "UNREVIEWED")
        self.assertEqual(self._verdict("u2", {"a.txt": "2\n"}), "NO-REPORT")


class TestSwitches(SyntheticRepo):
    def _switches(self, task, files):
        mkport(self.dir, task, files)
        branch = f"saguaro/q1-port-{task}"
        mb = git(self.dir, "merge-base", "main", branch).strip()
        return pb.detect_switches(self.dir, mb, branch)

    def test_getenv_and_helper_spellings_and_cmake(self):
        sw = self._switches("s1", {"src/x.cpp": (
            'const char* v = getenv("SAGUARO_ONE");\n'
            'const char* w = env_switch("SAGUARO_TWO");\n'
            'const char* u = saguaro_env("THREE");\n')})
        self.assertIn("SAGUARO_ONE", sw["env"])
        self.assertIn("SAGUARO_TWO", sw["env"])
        self.assertIn("SAGUARO_THREE", sw["env"])          # saguaro_env prepends SAGUARO_
        sw2 = self._switches("s2", {"CMakeLists.txt": "option(SAGUARO_FOUR \"x\" OFF)\n"})
        self.assertIn("SAGUARO_FOUR", sw2["cmake"])

    def test_report_text_is_not_a_switch_and_settings_are_never_toggled(self):
        sw = self._switches("s3", {
            "REPORT-port-s3.md": "the env SAGUARO_QUOTED matters here\n",
            "src/y.cpp": 'setenv("SAGUARO_SLOT_DIR", "1", 1);\n',
        })
        self.assertNotIn("SAGUARO_QUOTED", sw["env"])      # the report quotes it; the code does not read it
        self.assertNotIn("SAGUARO_SLOT_DIR", sw["env"])    # a _DIR name is a setting, never a toggle
        self.assertEqual(sw["env"], [])

    def test_code_files_drop_the_report_texts(self):
        mkport(self.dir, "s4", {"REPORT-port-s4.md": "r\n", "REVIEW-RESULT.md": "v\n",
                                "scratch/port-s4/run.sh": "#!/bin/sh\n", "src/z.cpp": "int z;\n"})
        branch = "saguaro/q1-port-s4"
        mb = git(self.dir, "merge-base", "main", branch).strip()
        self.assertEqual(pb.code_files(self.dir, mb, branch), ["src/z.cpp"])
        self.assertEqual(pb.runsh_path(self.dir, branch), "scratch/port-s4/run.sh")


class TestMerge(SyntheticRepo):
    def _ports(self):
        mkport(self.dir, "clean1", {"a.txt": "clean1\n", "new1.txt": "n\n"})
        mkport(self.dir, "clean2", {"new2.txt": "n\n"})
        mkport(self.dir, "clash", {"a.txt": "clash\n"})
        base = git(self.dir, "rev-parse", "main").strip()
        ports = [{"task": t, "branch": f"saguaro/q1-port-{t}"}
                 for t in ("clean1", "clean2", "clash")]
        return base, ports

    def test_clean_merges_carry_both_changes_and_a_code_conflict_blocks(self):
        base, ports = self._ports()
        r = pb.merge_all(self.dir, base, ports)
        self.assertEqual(r["status"]["clean1"], "MERGED")
        self.assertEqual(r["status"]["clean2"], "MERGED")
        self.assertTrue(r["status"]["clash"].startswith("BLOCKED"))
        self.assertIn("a.txt", r["status"]["clash"])
        self.assertIsNotNone(r["tree"])
        tree_files = git(self.dir, "ls-tree", "-r", "--name-only", r["tree"]).splitlines()
        self.assertIn("new1.txt", tree_files)               # clean1's file is in the tree
        self.assertIn("new2.txt", tree_files)               # clean2's file is in the tree
        a = git(self.dir, "show", f"{r['tree']}:a.txt")
        self.assertIn("clean1", a)                          # the chain carried clean1's a.txt
        self.assertNotIn("<<<<<<<", a)

    def test_meta_only_conflict_merges_as_merged_meta(self):
        mkport(self.dir, "meta1", {"REVIEW-RESULT.md": "VERDICT: MERGE one\n", "a.txt": "m1\n"})
        mkport(self.dir, "meta2", {"REVIEW-RESULT.md": "VERDICT: MERGE two\n", "b.txt": "m2\n"})
        base = git(self.dir, "rev-parse", "main").strip()
        r = pb.merge_all(self.dir, base, [{"task": t, "branch": f"saguaro/q1-port-{t}"}
                                          for t in ("meta1", "meta2")])
        self.assertEqual(r["status"]["meta1"], "MERGED")          # the first one merges clean
        self.assertTrue(r["status"]["meta2"].startswith("MERGED-META"))
        self.assertIn("REVIEW-RESULT.md", r["status"]["meta2"])
        self.assertIsNotNone(r["tree"])

    def test_strict_stops_at_the_first_conflict(self):
        base, ports = self._ports()
        r = pb.merge_all(self.dir, base, ports, strict=True)
        self.assertTrue(r["status"]["clash"].startswith("BLOCKED"))
        self.assertEqual(r["status"].get("clean2"), "MERGED")

    def test_modify_delete_conflict_blocks_with_the_file_named(self):
        # N1: a modify/delete conflict's wording carries no "Merge conflict in" line (and merge-tree's
        # conflict info is on stdout, stderr empty), so the block must still name the file instead of
        # reading "BLOCKED: " with nothing after it
        git(self.dir, "branch", "saguaro/q1-port-del1", "main")
        git(self.dir, "checkout", "-q", "saguaro/q1-port-del1")
        (self.dir / "a.txt").unlink()
        git(self.dir, "add", "-A")
        git(self.dir, "commit", "-qm", "del")
        git(self.dir, "checkout", "-q", "main")
        mkport(self.dir, "mod1", {"a.txt": "modified\n"})
        base = git(self.dir, "rev-parse", "main").strip()
        r = pb.merge_all(self.dir, base, [{"task": t, "branch": f"saguaro/q1-port-{t}"}
                                          for t in ("del1", "mod1")])
        self.assertEqual(r["status"]["del1"], "MERGED")
        self.assertTrue(r["status"]["mod1"].startswith("BLOCKED"))
        self.assertIn("a.txt", r["status"]["mod1"])

    def test_export_tree_lands_the_merged_files(self):
        base, ports = self._ports()
        r = pb.merge_all(self.dir, base, ports)
        dest = self.dir / "out" / "src"
        pb.export_tree(self.dir, r["tree"], dest)
        self.assertTrue((dest / "new1.txt").is_file())
        self.assertTrue((dest / "new2.txt").is_file())
        self.assertTrue((dest / "a.txt").is_file())

    def test_nothing_merged_leaves_acc_none_but_a_nonempty_base_tree(self):
        # L2: with no port merged, merge_all returns acc=None (nothing to build) yet tree = the BASE tree
        # (never empty), so the "no merged tree" guard must key on acc, not tree - the tree guard can't fire
        base = git(self.dir, "rev-parse", "main").strip()
        r = pb.merge_all(self.dir, base, [])
        self.assertIsNone(r["acc"])
        self.assertIsNotNone(r["tree"])                       # the base tree: the old guard never fired
        self.assertEqual(r["tree"], git(self.dir, "rev-parse", f"{base}^{{tree}}").strip())


class TestMergeBlockedRows(SyntheticRepo):
    """M2: a conflict-BLOCKED port's changes are NOT in the merged tree, so it must not be measured on
    it (its switch would toggle nothing - a false NEU row) and must not cite the shared A/B; main()'s
    dry-run gives it a MERGE-BLOCKED row instead (merge_all's docstring's promise)."""

    def _main_dry(self, tasks):
        cfg = self.dir / "cfg.json"
        cfg.write_text(json.dumps({"exe": "maya-qfn", "port": 5800}), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pb.main(["--repo", str(self.dir), "--base", "main", "--host", "t4",
                          "--config", str(cfg), "--dry-run", "--out", str(self.dir / "out")]
                         + ["--only", ",".join(tasks)])
        return rc, buf.getvalue()

    def test_blocked_port_gets_a_merge_blocked_row_and_is_not_measured(self):
        # alphabetical merge order: clash1 first (a.txt -> "first"), clash2 conflicts with it (BLOCKED),
        # clean1 touches another file and merges on top
        mkport(self.dir, "clean1", {"new1.txt": "n\n"})
        mkport(self.dir, "clash1", {"a.txt": "first\n"})
        mkport(self.dir, "clash2", {"a.txt": "second\n"})
        rc, text = self._main_dry(["clean1", "clash1", "clash2"])
        self.assertEqual(rc, 0)
        rows = {r.split("|")[1].strip(): r for r in text.splitlines() if r.startswith("| ")}
        self.assertEqual(rows["clean1"].split("|")[5].strip(), "-")     # measured-later placeholder
        self.assertIn("MERGE-BLOCKED", rows["clash2"])                  # the blocked port's row says so
        self.assertIn("a.txt", rows["clash2"])                          # and names the conflicting file
        self.assertNotIn("MERGE-BLOCKED", rows["clash1"])               # the one that merged does not
        self.assertIn("shared A/B", rows["clash1"])                     # ... and keeps the no-switch row
        self.assertNotIn("shared A/B", rows["clash2"])                  # the blocked one cites no A/B

    def test_no_switch_row_covers_only_the_merged_ports(self):
        # the shared-A/B note lists exactly the no-switch ports that merged, not the blocked one
        mkport(self.dir, "solo", {"new2.txt": "s\n"})
        mkport(self.dir, "clash1", {"a.txt": "first\n"})
        mkport(self.dir, "clash2", {"a.txt": "second\n"})
        rc, text = self._main_dry(["solo", "clash1", "clash2"])
        self.assertEqual(rc, 0)
        shared = [r for r in text.splitlines() if "shared A/B" in r]
        self.assertTrue(shared)
        for r in shared:
            self.assertNotIn("clash2", r)
        self.assertIn("solo", shared[0])
        self.assertIn("clash1", shared[0])


class TestExactnessOverride(SyntheticRepo):
    """N3: a typo'd --exactness mode is refused at parse time, before any arm runs - not a KeyError in
    the row pass after the whole measurement (results.json saved, but the run dies at the last step)."""

    def _cfg(self):
        cfg = self.dir / "cfg.json"
        cfg.write_text(json.dumps({"exe": "maya-qfn"}), encoding="utf-8")
        return cfg

    def test_typoed_mode_is_refused(self):
        mkport(self.dir, "x1", {"a.txt": "x\n"})
        with self.assertRaises(SystemExit):
            pb.main(["--repo", str(self.dir), "--base", "main", "--host", "t4",
                     "--config", str(self._cfg()), "--exactness", "x1=typo", "--dry-run",
                     "--out", str(self.dir / "out")])

    def test_valid_modes_pass_and_an_empty_mode_is_refused(self):
        mkport(self.dir, "x1", {"a.txt": "x\n"})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pb.main(["--repo", str(self.dir), "--base", "main", "--host", "t4",
                          "--config", str(self._cfg()), "--exactness", "x1=kl", "--dry-run",
                          "--out", str(self.dir / "out")])          # a valid mode: the run proceeds
        self.assertEqual(rc, 0)
        with self.assertRaises(SystemExit):
            pb.main(["--repo", str(self.dir), "--base", "main", "--host", "t4",
                     "--config", str(self._cfg()), "--exactness", "x1=", "--dry-run",
                     "--out", str(self.dir / "out")])


class TestHostClassesAndFamilies(unittest.TestCase):
    RUNSH = """#!/usr/bin/env bash
# host classes (the plan's 12-07 rule - which the change touches):
#   T4 sm_75 (CUDA):        APPLIES.  build BACKEND=cuda ARCH=75.
#   RX 9070 XT gfx1201 (HIP): APPLIES - the same sources compile for HIP.
#   P40 sm_61 (CUDA):       build only.
#   Mac Metal:              NOT APPLICABLE.
#
# modes:
#   ab ...
"""

    def test_parse_runsh_hosts(self):
        got = pb.parse_runsh_hosts(self.RUNSH)
        self.assertEqual(got, {"t4": "APPLIES", "amd": "APPLIES", "p40": "BUILD", "mac": "NA"})

    def test_runsh_section_wins_and_curated_falls_back(self):
        classes, src = pb.host_classes_for("x1", self.RUNSH, ["src/x.cpp"])
        self.assertEqual((classes, src), ({"t4", "amd"}, "run.sh"))
        classes, src = pb.host_classes_for("hip-int8-prefill", None, ["engines/qfn/src/x.cu"])
        self.assertEqual((classes, src), ({"amd"}, "curated"))
        classes, src = pb.host_classes_for("unknown-task", None, ["src/metal/x.cpp"])
        self.assertEqual((classes, src), ({"t4", "amd", "p40", "mac"}, "default"))
        classes, src = pb.host_classes_for("unknown-task", None, ["src/x.cpp"])
        self.assertEqual((classes, src), ({"t4", "amd", "p40"}, "default"))

    def test_no_host_section_falls_to_curated_then_default(self):
        classes, src = pb.host_classes_for("ple-reader-lock", "#!/bin/sh\n# nothing here\n", [])
        self.assertEqual((classes, src), ({"t4", "amd", "p40"}, "curated"))

    def test_families(self):
        fams, all_fams = pb.families_for(["engines/qfn/src/spec/x.cpp"])
        self.assertEqual((fams, all_fams), ({"qfn"}, False))
        fams, all_fams = pb.families_for(["src/core/glm_dflash.cu", "src/program/generate.cpp"])
        self.assertEqual((fams, all_fams), ({"glm"}, False))
        fams, all_fams = pb.families_for(["src/platform/memory.cpp", "tools/x.py"])
        self.assertEqual((fams, all_fams), (set(), True))
        fams, all_fams = pb.families_for(["serve/server.py", "src/metal/x.cpp"])
        self.assertEqual((fams, all_fams), ({"metal"}, True))   # serve/ grades against every engine


class TestArmsAndGrading(unittest.TestCase):
    PORT = {"task": "t", "n_code": 3, "switches": {"env": ["SAGUARO_X", "SAGUARO_Y"], "cmake": []},
            "runsh": None}

    def test_arms_interleave_off_on(self):
        arms = pb.arms_for(self.PORT, 2)
        self.assertEqual([(a["arm"], a["run"]) for a in arms],
                         [("off", 1), ("on", 2), ("off", 3), ("on", 4)])
        self.assertTrue(all(a["switch"] == ("SAGUARO_X" if a["arm"] == "on" else None) for a in arms))

    def test_arms_reps_and_override(self):
        arms = pb.arms_for(self.PORT, 1, {"t": "SAGUARO_Z"})
        self.assertEqual([a["arm"] for a in arms], ["off", "on"])
        self.assertEqual(arms[1]["switch"], "SAGUARO_Z")
        nosw = dict(self.PORT, switches={"env": [], "cmake": ["SAGUARO_C"]})
        self.assertIsNone(pb.arms_for(nosw, 2))
        noc = dict(self.PORT, n_code=0)
        self.assertIsNone(pb.arms_for(noc, 2))

    def test_port_switch_primary_and_curated(self):
        self.assertEqual(pb.port_switch(self.PORT), "SAGUARO_X")
        self.assertEqual(pb.port_switch(dict(self.PORT, task="hy4-lend")), "SAGUARO_HY4_LEND")

    def test_exactness_mode(self):
        self.assertEqual(pb.exactness_mode("basalt-gate-expf"), "kl")
        self.assertEqual(pb.exactness_mode("ds4-layer-yield"), "identity")
        self.assertEqual(pb.exactness_mode("ds4-layer-yield", "kl"), "kl")

    def test_delta_and_grade_band(self):
        self.assertEqual(pb.delta_pct(100, 110), 10.0)
        self.assertIsNone(pb.delta_pct(0, 10))
        self.assertEqual(pb.grade(2.5, True, "identity", 2.0), "POS")
        self.assertEqual(pb.grade(-2.5, True, "identity", 2.0), "NEG")
        self.assertEqual(pb.grade(1.9, True, "identity", 2.0), "NEU")
        self.assertEqual(pb.grade(-2.0, True, "identity", 2.0), "NEG")
        self.assertEqual(pb.grade(5.0, False, "identity", 2.0), "DIFFERS")
        self.assertEqual(pb.grade(5.0, False, "kl", 2.0), "KL-OWED")
        self.assertEqual(pb.grade(None, True, "identity", 2.0), "-")

    def test_parse_done(self):
        log = "INFO x\nT 5\nDONE 129 2048 512.5 3000.25 stop\nDONE 7 10 1.0 2.0 stop\n"
        self.assertEqual(pb.parse_done(log), (7, 10, 1.0, 2.0, "stop"))   # the LAST one
        self.assertIsNone(pb.parse_done("INFO x\nT 5\n"))

    def test_probe_figures_timings_then_done_then_wall(self):
        # the reply's timings (serve/server.py's request_timings, llama.cpp's names) are the exact source:
        # predicted_per_second for decode, prompt_per_second for the read8k probe's read
        reply = {"timings": {"prompt_n": 8192, "prompt_ms": 4096.0, "prompt_per_second": 2000.0,
                             "predicted_n": 128, "predicted_ms": 3200.0, "predicted_per_second": 40.0}}
        self.assertEqual(pb.probe_figures("read8k", reply, 8, 12.5), (40.0, "timings", 2000.0))
        self.assertEqual(pb.probe_figures("decode", reply, 128, 3.4), (40.0, "timings", None))
        # timings without the per-second fields: recomputed from the ms/n fields
        tim = {"predicted_n": 64, "predicted_ms": 1600.0, "prompt_n": 100, "prompt_ms": 50.0}
        self.assertEqual(pb.probe_figures("decode", {"timings": tim}, 64, 1.7), (40.0, "timings", None))
        self.assertEqual(pb.probe_figures("read8k", {"timings": tim}, 8, 0.1), (40.0, "timings", 2000.0))
        # no timings on the reply: the engine log's DONE line (the server's fallback source)
        done = (129, 8192, 4096.0, 3000.0, "stop")
        self.assertEqual(pb.probe_figures("read8k", {}, 8, 12.5, done), (42.67, "done", 2000.0))
        self.assertEqual(pb.probe_figures("decode", {}, 128, 3.2, done), (42.67, "done", None))
        # neither: wall time, and the read stays empty rather than invented
        self.assertEqual(pb.probe_figures("decode", {}, 128, 3.2), (40.0, "wall", None))
        self.assertEqual(pb.probe_figures("read8k", {}, 8, 0.5), (16.0, "wall", None))
        # nothing measured at all
        self.assertEqual(pb.probe_figures("decode", {}, 0, 1.0), (None, None, None))

    def test_figures_and_row(self):
        port = dict(self.PORT, task="demo", runsh="scratch/demo/run.sh")
        def arm(a, run, tps, sha, read=None):
            probes = {"decode": {"tps": tps, "sha": sha, "src": "done"},
                      "chat1": {"sha": sha, "src": "done"},
                      "chat2": {"sha": sha, "src": "done"}}
            if read is not None:
                probes["read8k"] = {"tps": 1.0, "read_tps": read, "sha": sha, "src": "done"}
            return {"port": "demo", "arm": a, "run": run, "probes": probes}
        results = {"arms": [arm("off", 1, 40.0, "aaa", 1000.0), arm("on", 2, 44.0, "aaa", 1100.0),
                            arm("off", 3, 41.0, "aaa", 1010.0), arm("on", 4, 43.0, "aaa", 1090.0)]}
        fig = pb.port_figures(results, "demo")
        self.assertEqual(fig["off_tps"], 40.5)
        self.assertEqual(fig["on_tps"], 43.5)
        self.assertTrue(fig["exact"])
        row = pb.port_row(port, "t4", "qfn", fig, 2.0, "identity")
        self.assertIn("POS", row)
        self.assertIn("40.5->43.5", row)
        self.assertIn("same", row)
        # the inexact arm set: DIFFERS on an identity port
        results["arms"][1]["probes"]["chat1"]["sha"] = "bbb"
        fig2 = pb.port_figures(results, "demo")
        self.assertFalse(fig2["exact"])
        self.assertIn("DIFFERS", pb.port_row(port, "t4", "qfn", fig2, 2.0, "identity"))
        self.assertIn("KL-OWED", pb.port_row(port, "t4", "qfn", fig2, 2.0, "kl"))
        # L1: the finished row names the --switch override that was actually toggled, not the first env
        row_ovr = pb.port_row(port, "t4", "qfn", fig, 2.0, "identity", switch_over={"demo": "SAGUARO_Z"})
        self.assertIn("SAGUARO_Z", row_ovr)
        self.assertNotIn("SAGUARO_X", row_ovr)

    def test_render_and_update_results(self):
        rows = [pb.render_row("t1", "t4", "qfn", "SAGUARO_X", "POS", "10->12 (+20.0%)", "same",
                              "100->110", "same", "scratch/t1/run.sh", ""),
                pb.render_row("t2", "t4", "glm", None, "NEU", "5->5 (+0.0%)", "same", "-", "same",
                              None, "shared A/B")]
        path = Path(_scratch_root()) / "pb-results-test.md"
        if path.exists():
            path.unlink()
        pb.update_results(path, rows)
        pb.update_results(path, [pb.render_row("t1", "t4", "qfn", "SAGUARO_X", "NEG", "12->9 (-25.0%)",
                                               "differ", "110->90", "DIFFERS", "scratch/t1/run.sh", ""),
                                 pb.render_row("t3", "mac", "metal", None, "NEU", "-", "-", "-", "-",
                                               None, "")])
        text = path.read_text(encoding="utf-8")
        path.unlink()
        self.assertIn("| t1 | t4 | qfn | SAGUARO_X | NEG |", text)     # replaced, not duplicated
        self.assertNotIn("10->12", text)
        self.assertIn("| t2 | t4 | glm | - | NEU |", text)             # carried through
        self.assertIn("| t3 | mac | metal | - | NEU |", text)          # appended
        self.assertEqual(len([l for l in text.splitlines() if l.startswith("| t1 |")]), 1)

    def test_update_results_seeds_a_header_into_an_existing_headerless_file(self):
        # N2: an existing but empty --results file (or one with bare rows and no header) gets ROW_HEAD
        path = Path(_scratch_root()) / "pb-results-n2-test.md"
        if path.exists():
            path.unlink()
        path.write_text("", encoding="utf-8")                      # an empty file exists already
        pb.update_results(path, [pb.render_row("t1", "t4", "qfn", "SAGUARO_X", "NEU", "-", "-", "-",
                                               "-", None, "")])
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith(pb.ROW_HEAD))              # the header was seeded on top
        self.assertIn("| t1 | t4 | qfn |", text)
        path.unlink()

    def test_build_cmds_per_host(self):
        self.assertIn("--backend cuda", " ".join(pb.build_cmds("t4", "s", "b")))
        self.assertIn("75", pb.build_cmds("t4", "s", "b"))
        self.assertIn("gfx1201", pb.build_cmds("amd", "s", "b"))
        self.assertIn("61", pb.build_cmds("p40", "s", "b"))
        self.assertNotIn("--arch", pb.build_cmds("mac", "s", "b"))
        self.assertTrue(pb.build_cmds("t4", "s", "b")[1].endswith("build.py"))
        self.assertIn(str(Path("s") / "tools" / "build.py"), pb.build_cmds("t4", "s", "b"))

    def test_find_binary(self):
        d = Path(tempfile.mkdtemp(prefix="pb-bin-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "bin").mkdir()
        (d / "bin" / "saguaro-qfn").write_text("#!/bin/sh\n", encoding="utf-8")
        self.assertEqual(pb.find_binary(d, "saguaro-qfn"), str(d / "bin" / "saguaro-qfn"))
        self.assertIsNone(pb.find_binary(d, "maya-hy4"))
        self.assertIsNone(pb.find_binary(d / "nope", "x"))

    def test_port_guard_refuses_production_and_the_config_port(self):
        class A:
            port = 5812
        with self.assertRaises(SystemExit):
            pb.port_guard(A(), {})
        class B:
            port = 5981
        with self.assertRaises(SystemExit):
            pb.port_guard(B(), {"port": 5981})
        pb.port_guard(B(), {"port": 5800})                      # no raise: the shapes are allowed


@unittest.skipUnless((REAL_REPO / ".git").exists(), "the real repo")
class TestRealRepo(unittest.TestCase):
    """The collection over this worktree's own q1-port branches - stable facts at this checkout.

    CI (unittest discover -s tools) picks this module up on every push/PR, in a checkout with a single
    ref: no refs/heads/saguaro/dev and no q1-port-* branches.  collect() raises SystemExit on a missing
    base ref - which unittest does NOT catch, killing the whole discover run - and the counts/verdicts
    below are this checkout's own, so the class SKIPS wherever those prerequisites are absent (the
    house skips on a missing prerequisite: test_alloc_recovery.py's skipIf, test_crash_trace_page_parity's
    skipTest); the synthetic and pure-logic halves carry on everywhere else."""

    @classmethod
    def setUpClass(cls):
        try:
            ports = pb.collect(REAL_REPO, "saguaro/dev")
        except SystemExit:
            raise unittest.SkipTest("saguaro/dev does not resolve in this checkout (a CI clone)")
        tasks = {p["task"] for p in ports}
        if len(ports) < 38 or not {"hy4-lend", "maya-1166", "basalt-sizing", "ds4-decode-graphs"} <= tasks:
            raise unittest.SkipTest(f"this checkout's q1-port set differs ({len(ports)} branches)")
        cls.ports = {p["task"]: p for p in ports}

    def test_collection_covers_the_port_branches(self):
        self.assertGreaterEqual(len(self.ports), 38)
        self.assertIn("hy4-lend", self.ports)
        self.assertIn("maya-1166", self.ports)
        self.assertNotIn("card-batch", {t for t in self.ports})

    def test_verdicts(self):
        self.assertEqual(self.ports["maya-1166"]["verdict"], "MERGE-WITH-NITS")
        self.assertEqual(self.ports["basalt-sizing"]["verdict"], "MERGE")
        self.assertEqual(self.ports["basalt-robustness"]["verdict"], "FIXED")

    def test_no_code_ports(self):
        for task in ("basalt-sizing", "poly-defect-audit", "strata-dflash2-hip", "poly-stage-next",
                     "poly-batchmtp-prefix", "poly-indexer-tiled"):
            self.assertEqual(self.ports[task]["n_code"], 0, task)

    def test_switches(self):
        self.assertIn("SAGUARO_GLM_LOOKUP", self.ports["maya-1166"]["switches"]["env"])
        self.assertIn("SAGUARO_DS4_GRAPHS", self.ports["ds4-decode-graphs"]["switches"]["env"])
        self.assertIn("SAGUARO_GR_EXPF_GATES", self.ports["basalt-gate-expf"]["switches"]["cmake"])
        self.assertEqual(pb.port_switch(self.ports["hy4-lend"]), "SAGUARO_HY4_LEND")
        self.assertEqual(pb.port_switch(self.ports["ds4-decode-graphs"]), "SAGUARO_DS4_GRAPHS")
        # basalt-sizing's REPORT names five envs; its diff is the report itself - no switch
        self.assertEqual(self.ports["basalt-sizing"]["switches"]["env"], [])

    def test_host_classes(self):
        self.assertIn("mac", self.ports["maya-941-metal"]["classes"])       # its run.sh says mac APPLIES
        self.assertEqual(self.ports["poly-hip-gdn-scan"]["classes"], {"amd"})   # run.sh: t4/p40/mac NA
        self.assertEqual(self.ports["hip-int8-prefill"]["classes"], {"amd"})    # curated
        self.assertEqual(self.ports["maya-1166"]["classes"], {"t4"})            # curated (T4 home)
        self.assertEqual(self.ports["maya-630"]["classes"], {"t4"})             # run.sh: amd/p40 build only

    def test_families(self):
        self.assertEqual(self.ports["maya-1166"]["families"], {"glm"})
        self.assertFalse(self.ports["maya-1166"]["grades_all"])
        self.assertEqual(self.ports["hy4-lend"]["families"], {"hy4"})
        self.assertEqual(self.ports["basalt-memhold"]["families"], {"qfn"})
        self.assertTrue(self.ports["maya-941-metal"]["grades_all"])            # serve/ half

    def test_dry_run_main_prints_the_plan_and_runs_nothing(self):
        cfg = REAL_REPO / "configs" / "Hy4-Flash-Maya-S-IQ2_S.json"
        out = Path(_scratch_root()) / "pb-dryrun-out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pb.main(["--host", "t4", "--config", str(cfg), "--only", "hy4-lend",
                          "--dry-run", "--out", str(out)])
        text = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(pb.ROW_HEAD, text)
        self.assertIn("hy4-lend", text)
        self.assertIn("SAGUARO_HY4_LEND", text)
        self.assertIn("dry-run", text)
        self.assertFalse(out.exists())                       # dry-run writes no run folder


if __name__ == "__main__":
    unittest.main()