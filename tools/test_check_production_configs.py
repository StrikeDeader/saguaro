"""tools/test_check_production_configs.py - the P6 item 10 gate check's pins (ref/PLAN-migration.md P6
item 10: "no overrides in production configs (gate check)"; ARCH 4's layer 4).

  * a config carrying an override the tuning table already gives - an env switch equal to the row's
    default (SAGUARO_MMQ_DIRECT=1, the sm_75 row; SAGUARO_TOPK_REG_MIN_BLOCKS as a string against the
    TOML int) - FAILS the check (rc 1), naming the key, the row that gives it and the fix (the stock
    --update's migration drops it);
  * an override that DIFFERS from the row's default is a NOTE, never a FAIL (rc 0): the migration keeps
    those - dropping one would change an answer - and the operator's call it is;
  * unknown switches and configs without an env block are clean (rc 0, the OK line);
  * the bare-key twin: a config carrying MMQ_DIRECT=1 (the pre-1.3.2 name) fails on the SAGUARO_ twin's
    row;
  * --install checks an install's configs through config_names' list (the sidecars beside them out), a
    missing folder and a folder without configs are clean ("nothing to check", the build-log step's rule);
  * the checked-in fixtures: the unmigrated mangonel fixture FAILS on its one redundant key, its migrated
    copy, mortar's GLM with Turbo and the other three hosts' fixtures are clean;
  * a config that cannot be read is reported, rc 2.

CPU only, no engine, no GPU: python -m unittest tools.test_check_production_configs -v
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import check_production_configs as CPC  # noqa: E402

SCRATCH = ROOT / "scratch" / "test_check_production_configs"
FIXTURES = ROOT / "tests" / "fixtures" / "live_configs"


def run_main(argv, arch="sm_75") -> tuple:
    argv = ["--arch", arch, *argv]          # (the T4's rows, whatever card this machine has)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = CPC.main(argv)
    return rc, out.getvalue() + err.getvalue()


def cfg_file(directory: Path, name: str, env: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps({"exe": "bin/x", "args": ["--max-context", "64"], "env": env}, indent=1),
                    encoding="utf-8")
    return path


class TheVerdicts(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_an_override_the_table_already_gives_fails(self):
        path = cfg_file(SCRATCH, "saguaro-x.json", {"SAGUARO_MMQ_DIRECT": "1"})
        rc, out = run_main([str(path)])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", out)
        self.assertIn("SAGUARO_MMQ_DIRECT=1", out)
        self.assertIn("tuning/qfn.toml sm_75 row: 1", out)
        self.assertIn("the stock --update's migration drops it", out)

    def test_the_comparison_is_numeric(self):
        # (the rows carry ints, the config's env strings: "4096" against 4096 fails, "4097" notes)
        rc, out = run_main([str(cfg_file(SCRATCH, "saguaro-a.json", {"SAGUARO_TOPK_REG_MIN_BLOCKS": "4096"}))], arch="gfx1151")
        self.assertEqual(rc, 1)
        rc, out = run_main([str(cfg_file(SCRATCH, "saguaro-b.json", {"SAGUARO_TOPK_REG_MIN_BLOCKS": "4097"}))], arch="gfx1151")
        self.assertEqual(rc, 0)
        self.assertIn("NOTE", out)
        self.assertIn("an override of the tuning default 4096", out)

    def test_a_differing_override_is_a_note_not_a_fail(self):
        path = cfg_file(SCRATCH, "saguaro-y.json", {"SAGUARO_MMQ_DIRECT": "0", "SAGUARO_NO_HOME": "1"})
        rc, out = run_main([str(path)])
        self.assertEqual(rc, 0)
        self.assertIn("NOTE", out)
        self.assertNotIn("FAIL saguaro", out)            # (the summary's "0 FAIL" is not a finding)
        self.assertIn("kept by the migration", out)
        self.assertNotIn("SAGUARO_NO_HOME", out)          # (unknown: neither FAIL nor NOTE)

    def test_a_clean_config_and_one_without_an_env_block(self):
        rc, out = run_main([str(cfg_file(SCRATCH, "saguaro-z.json", {"SAGUARO_NO_HOME": "1"}))])
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)
        path = SCRATCH / "saguaro-noenv.json"
        path.write_text(json.dumps({"exe": "bin/x", "args": ["--max-context", "64"]}), encoding="utf-8")
        rc, out = run_main([str(path)])
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)

    def test_the_bare_key_fails_on_its_saguaro_twins_row(self):
        rc, out = run_main([str(cfg_file(SCRATCH, "saguaro-old.json", {"MMQ_DIRECT": "1"}))])
        self.assertEqual(rc, 1)
        self.assertIn("MMQ_DIRECT=1", out)

    def test_an_unreadable_config_is_reported(self):
        rc, out = run_main([str(SCRATCH / "nope.json")])
        self.assertEqual(rc, 2)
        self.assertIn("cannot read", out)


class TheInstallFolder(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_install_checks_the_configs_and_leaves_the_sidecars_out(self):
        cfg_file(SCRATCH, "saguaro-x.json", {"SAGUARO_MMQ_DIRECT": "1"})
        sidecar = SCRATCH / "saguaro-x.turbo.json"       # (a Turbo sidecar beside it: not a config)
        sidecar.write_text(json.dumps({"exe": "bin/x", "args": [], "env": {"SAGUARO_MMQ_DIRECT": "1"}}),
                           encoding="utf-8")
        rc, out = run_main(["--install", str(SCRATCH)])
        self.assertEqual(rc, 1)
        self.assertEqual(out.count("FAIL saguaro-x.json"), 1)   # (the config's key only; the summary line's
                                                                #  "1 FAIL" is not a second finding)

    def test_a_missing_folder_and_a_folder_without_configs_are_clean(self):
        rc, out = run_main(["--install", str(SCRATCH / "nope")])
        self.assertEqual(rc, 0)
        self.assertIn("nothing to check", out)
        rc, out = run_main(["--install", str(SCRATCH)])
        self.assertEqual(rc, 0)
        self.assertIn("nothing to check", out)


class TheFixtures(unittest.TestCase):
    def test_the_unmigrated_mangonel_fails_and_the_migrated_is_clean(self):
        rc, out = run_main([str(FIXTURES / "mangonel-qwen4-1m-x16.json")])
        self.assertEqual(rc, 1)
        self.assertIn("SAGUARO_MMQ_DIRECT=1", out)
        rc, out = run_main([str(FIXTURES / "mangonel-qwen4-1m-x16.migrated.json")])
        self.assertEqual(rc, 0)
        self.assertIn("OK", out)

    def test_the_other_four_fixtures_are_clean(self):
        for name in ("mortar-qwen4-hip", "mortar-glm-turbo", "paul-qwen4-2x512k", "mac-qwen4-metal"):
            with self.subTest(name):
                rc, out = run_main([str(FIXTURES / f"{name}.json")])
                self.assertEqual(rc, 0, out)
                self.assertIn("OK", out)


class AfterTheUpdate(unittest.TestCase):
    """--after-update (q1-fix-140b4-pair): on a prerelease production runs the older release, so the gate checks
    what production WILL look like - copies in a work folder, the candidate's own migration over them; a key the
    migration removes is a NOTE, one that survives it FAILS, and the production install is only read."""

    def setUp(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        (SCRATCH / "prod").mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def _prod(self, name, env):
        path = cfg_file(SCRATCH / "prod", name, env)
        return path, path.read_bytes()

    def test_a_key_the_migration_removes_passes_with_a_note(self):
        # (mangonel's beta.4 FAIL: v1.3.11's Qwen4 config with SAGUARO_MMQ_DIRECT=1, the sm_75 row's value)
        path, before = self._prod("saguaro-qwen4-35b-a3b-ud-q4_k_xl.json",
                                  {"SAGUARO_MMQ_DIRECT": "1", "SAGUARO_NO_LARGEPAGES": "1"})
        work = SCRATCH / "work"
        rc, out = run_main(["--install", str(SCRATCH / "prod"), "--after-update", "--work", str(work)])
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE saguaro-qwen4-35b-a3b-ud-q4_k_xl.json: SAGUARO_MMQ_DIRECT=1 - the stock --update's "
                      "migration removes it", out)
        self.assertNotIn("FAIL", out.replace("0 FAIL", ""))
        self.assertEqual(path.read_bytes(), before)                     # (production only read)
        self.assertEqual(sorted(p.name for p in (SCRATCH / "prod").iterdir()), [path.name])
        migrated = json.loads((work / f"00-{path.name}").with_name(f"00-{path.stem}.migrated.json")
                              .read_text(encoding="utf-8"))
        self.assertNotIn("SAGUARO_MMQ_DIRECT", migrated["env"])
        self.assertEqual(migrated["env"]["SAGUARO_NO_LARGEPAGES"], "1")   # (an unknown key is kept)

    def test_a_key_the_migration_does_not_handle_fails(self):
        path, before = self._prod("saguaro-qwen3.8-flash-next-iq3_s.json", {"SAGUARO_DENSE_F32": "1"})
        defaults = CPC.MC.tuning_defaults()
        self.assertIn("SAGUARO_DENSE_F32", defaults)          # (the sm_61 row Paul's beta.4 FAIL named)

        def misses_it(cfg, d, archs, machine_env=None):           # (a migration that leaves the key: it survives)
            new, changes = CPC.MC.migrate(cfg, {k: v for k, v in d.items() if k != "SAGUARO_DENSE_F32"}, archs,
                                          machine_env)
            return new, changes

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc, n_fails, _ = CPC.check_after_update([path], defaults, SCRATCH / "work", migrate=misses_it,
                                                   archs=frozenset({"sm_61"}))
        self.assertEqual(rc, 1, out.getvalue())
        self.assertEqual(n_fails, 1)
        self.assertIn("FAIL saguaro-qwen3.8-flash-next-iq3_s.json: SAGUARO_DENSE_F32=1", out.getvalue())
        self.assertIn("survives the stock --update's migration", out.getvalue())
        self.assertEqual(path.read_bytes(), before)
        # ... and the real migration removes it: a NOTE, rc 0
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc, n_fails, _ = CPC.check_after_update([path], defaults, SCRATCH / "work2",
                                                   archs=frozenset({"sm_61"}))
        self.assertEqual((rc, n_fails), (0, 0), out.getvalue())
        self.assertIn("NOTE saguaro-qwen3.8-flash-next-iq3_s.json: SAGUARO_DENSE_F32=1", out.getvalue())

    def test_the_default_work_folder_is_on_disk_under_the_tree_and_goes_at_the_end(self):
        self._prod("saguaro-x.json", {"SAGUARO_MMQ_DIRECT": "1"})
        rc, out = run_main(["--install", str(SCRATCH / "prod"), "--after-update"])
        self.assertEqual(rc, 0, out)
        line = next(l for l in out.splitlines() if l.startswith("# the configs copied to "))
        work = Path(line[len("# the configs copied to "):].split(", migrated")[0])
        self.assertEqual(work.parent, ROOT / "var" / "gate-work")
        self.assertTrue(work.name.startswith("prod-configs-"))
        self.assertFalse(str(work).startswith("/tmp/"))
        self.assertFalse(work.exists(), "the check's own work folder goes when the check ends "
                                        "(the plan tools-tmp-cleanup)")

    def test_keep_work_keeps_the_default_work_folder_and_prints_its_path(self):
        self._prod("saguaro-x.json", {"SAGUARO_MMQ_DIRECT": "1"})
        rc, out = run_main(["--install", str(SCRATCH / "prod"), "--after-update", "--keep-work"])
        self.assertEqual(rc, 0, out)
        line = next(l for l in out.splitlines() if l.startswith("# the configs copied to "))
        work = Path(line[len("# the configs copied to "):].split(", migrated")[0])
        try:
            self.assertTrue(work.is_dir(), "--keep-work keeps the check's own folder")
            self.assertIn("kept for debugging", out)
            self.assertIn(str(work), out)          # (the kept folder's path prints)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()