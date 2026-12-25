#!/usr/bin/env python3
"""tools/test_p40_sweep_disk.py - PLAN-s1-sweep-disk, no card and no model: the P40 sweep harness
(tools/card_tests/p40_sweep.sh) run from Paul's production install left 189 GB of sessions.* folders in
engines/qfn/p40-sweep (run1 69 GB, run2 111 GB, ~74 folders of ~1.5 GB) and took the box's disk to 99%.
The three guards, tested with bash -n, the option parser driven through --dry-run (which exits before the
card guard, so no nvidia-smi, no llama-swap, no server, no model) and the cleanup / space functions
extracted from the script and run in a temp dir:

  * the default --out lives OUTSIDE the tree the script runs from (${XDG_CACHE_HOME:-$HOME/.cache}/
    saguaro-sweep/<time>), and an --out whose path or any parent holds saguaro.py next to a saguaro-*.json
    (an install) is refused unless --out-inside - while an --out inside a plain checkout stays allowed
    (tools/test_p40_sweep_report.py depends on that);
  * an arm's sessions.* folder goes the moment the arm is done, and finish() - wired to EXIT, INT and TERM -
    removes every one of them, so Ctrl-C cannot leave folders behind; only logs, configs and runs.jsonl stay;
  * before a single server starts, space_gate refuses (one line) when the filesystem under --out cannot hold
    TOTAL arms x the session size the config can write (session_size_estimate reads the config's own session
    folder; 20 GB per arm when it says nothing), and the run ends by printing its folder's byte count.

    /opt/llm/saguaro/.venv/bin/python tools/test_p40_sweep_disk.py    (or python3; needs bash and df)"""
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "tools" / "card_tests" / "p40_sweep.sh"
SCRATCH = ROOT / "scratch" / ("test-p40-sweep-disk-%d" % os.getpid())


def script_text():
    return SWEEP.read_text(encoding="utf-8")


def bash_fn(name):
    """the named function's exact text, taken from the script so the harness runs the shipped code."""
    m = re.search(r"^%s\(\) \{.*?^\}" % re.escape(name), script_text(), re.M | re.S)
    assert m, "no %s() in p40_sweep.sh" % name
    return m.group(0)


def harness(fns, setup, call):
    """bash with the named script functions sourced, `setup` lines run first, then `call`."""
    body = "set -u -o pipefail\n" + "\n".join(bash_fn(f) for f in fns) + "\n" + setup + "\n" + call
    return subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=60)


def sweep(args, env=None):
    """the script itself, driven from the repo root the way every caller runs it."""
    e = dict(os.environ, PYTHON=sys.executable)
    e.update(env or {})
    return subprocess.run(["bash", str(SWEEP)] + args, capture_output=True, text=True,
                          timeout=120, cwd=str(ROOT), env=e)


@unittest.skipIf(os.name == "nt", "p40_sweep.sh is a bash harness (df, du, traps); Windows' bash is the WSL "
                 "stub - with no distribution installed, every call ends in its store message")
class SweepDiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True)
        (SCRATCH / "fake.json").write_text("{}", encoding="utf-8")   # --dry-run only needs the file to exist

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SCRATCH, ignore_errors=True)

    # ---- bash -n ---------------------------------------------------------------------------------------------
    def test_sweep_script_is_bash_clean(self):
        subprocess.run(["bash", "-n", str(SWEEP)], check=True)

    # ---- step 1: the default --out and the install refusal ---------------------------------------------------
    def test_default_out_is_the_cache_folder_outside_the_tree(self):
        cache = SCRATCH / "cache"
        cache.mkdir()
        p = sweep(["--dry-run"], env={"CFG": str(SCRATCH / "fake.json"), "XDG_CACHE_HOME": str(cache)})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        m = re.search(r"out: (\S+)\n", p.stdout)
        self.assertIsNotNone(m, p.stdout)
        self.assertRegex(m.group(1), re.escape(str(cache)) + r"/saguaro-sweep/\d{8}-\d{6}$")

    def fake_install(self, name="install"):
        inst = SCRATCH / name
        inst.mkdir(parents=True, exist_ok=True)
        (inst / "saguaro.py").write_text("", encoding="utf-8")
        (inst / "saguaro-fake.json").write_text("{}", encoding="utf-8")
        return inst

    def test_out_inside_an_install_is_refused(self):
        inst = self.fake_install()
        p = sweep(["--dry-run", "--out", str(inst / "sweep")], env={"CFG": str(SCRATCH / "fake.json")})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--out-inside", p.stderr)
        self.assertIn(str(inst), p.stderr)          # names the install it refused to write into
        self.assertFalse((inst / "sweep").exists())  # and wrote nothing

    def test_out_inside_an_install_allowed_with_out_inside(self):
        inst = self.fake_install("install-allowed")
        p = sweep(["--dry-run", "--out", str(inst / "sweep"), "--out-inside"],
                  env={"CFG": str(SCRATCH / "fake.json")})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("out: " + str(inst / "sweep"), p.stdout)

    def test_out_inside_a_plain_checkout_stays_allowed(self):
        # tools/test_p40_sweep_report.py passes --out scratch/...: a checkout has saguaro.py but no
        # saguaro-*.json beside it, so it is not an install and must keep working
        p = sweep(["--dry-run", "--out", str(SCRATCH / "plain-out")], env={"CFG": str(SCRATCH / "fake.json")})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    # ---- step 2: the session folders -------------------------------------------------------------------------
    def seeded_sweep_dir(self, name):
        d = SCRATCH / name
        for sess in ("sessions.111-a", "sessions.222-b"):
            (d / sess / "conv").mkdir(parents=True)
            (d / sess / "conv" / "slot-0.bin").write_bytes(b"x" * 512)
        (d / "runs.jsonl").write_text("{}", encoding="utf-8")
        (d / "serve-1-1-off.log").write_text("log", encoding="utf-8")
        (d / "cfg").mkdir()
        return d

    def test_sessions_cleanup_all_keeps_logs_and_report(self):
        d = self.seeded_sweep_dir("sweep1")
        p = harness(["sessions_cleanup_all"], 'DIR="%s"' % d, "sessions_cleanup_all")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((d / "sessions.111-a").exists())
        self.assertFalse((d / "sessions.222-b").exists())
        for keep in ("runs.jsonl", "serve-1-1-off.log", "cfg"):
            self.assertTrue((d / keep).exists(), keep)

    def test_ctrl_c_trap_removes_every_session_folder(self):
        d = self.seeded_sweep_dir("sweep2")
        p = harness(["port_pids", "cleanup", "sessions_cleanup_all", "finish"],
                    'DIR="%s"\nLOCK_DONE=""\ntrap finish EXIT\ntrap \'finish; exit 130\' INT\n' % d,
                    "kill -INT $$\necho NOT-REACHED")
        self.assertEqual(p.returncode, 130, p.stdout + p.stderr)
        self.assertNotIn("NOT-REACHED", p.stdout)
        self.assertFalse((d / "sessions.111-a").exists())
        self.assertFalse((d / "sessions.222-b").exists())
        self.assertTrue((d / "runs.jsonl").exists())

    def test_traps_are_wired_and_the_old_mmin_line_is_gone(self):
        src = script_text()
        self.assertIn("trap finish EXIT", src)
        self.assertRegex(src, r"trap 'finish; exit 130' INT")
        self.assertRegex(src, r"trap 'finish; exit 143' TERM")
        self.assertIn("sessions_cleanup_all\n}", src)          # finish() ends by clearing the session folders
        self.assertGreaterEqual(src.count('rm -rf "$sess"'), 2)  # run_one AND warm_run drop their own folder
        self.assertNotIn("-mmin +10", src)                      # the 10-min-only sweep of other runs is gone

    # ---- step 3: the space gate and the folder byte count ------------------------------------------------------
    @unittest.skipIf(sys.platform == "darwin", "the sweep reads sizes with GNU df -B1 and du -sb")
    def test_space_gate_refuses_with_one_line_and_passes_with_room(self):
        p = harness(["space_gate"], "", 'space_gate "%s" 1000000000000000000 "test why"' % SCRATCH)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(len([ln for ln in p.stdout.splitlines() if ln.strip()]), 1)
        self.assertIn("STOP:", p.stdout)
        self.assertIn("point --out at a filesystem with room", p.stdout)
        p = harness(["space_gate"], "", 'space_gate "%s" 1 "test why"' % SCRATCH)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.strip(), "")

    def fake_cfg_with_sessions(self, name, sess_files):
        d = SCRATCH / name
        sess = d / "sessions"
        sess.mkdir(parents=True)
        for fname, size in sess_files.items():
            f = sess / fname
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"z" * size)
        cfg = d / "saguaro-x.json"
        cfg.write_text(json.dumps({"args": ["--model", "m.gguf", "--session-dir", "sessions"]}), encoding="utf-8")
        return cfg

    def test_session_size_estimate_reads_the_configs_own_session_folder(self):
        cfg = self.fake_cfg_with_sessions("cfgsess", {"conv1/slot-0.bin": 1234, "conv1/slot-0.meta": 90})
        p = harness(["session_size_estimate"],
                    'PYTHON="%s"\nCFG_SRC="%s"' % (sys.executable, cfg), "session_size_estimate")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.strip(), "1234")   # the biggest single file: one conversation's slot

    def test_session_size_estimate_says_unknown_without_a_session_folder(self):
        d = SCRATCH / "cfgsess-none"
        d.mkdir(parents=True)
        cfg = d / "saguaro-y.json"
        cfg.write_text(json.dumps({"args": ["--model", "m.gguf"]}), encoding="utf-8")
        p = harness(["session_size_estimate"],
                    'PYTHON="%s"\nCFG_SRC="%s"' % (sys.executable, cfg), "session_size_estimate")
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout.strip(), "")       # the caller then uses the 20 GB fallback

    @unittest.skipIf(sys.platform == "darwin", "the sweep reads sizes with GNU df -B1 and du -sb")
    def test_run_folder_bytes_counts_the_folder(self):
        d = SCRATCH / "counted"
        d.mkdir()
        (d / "runs.jsonl").write_bytes(b"q" * 4096)
        p = harness(["run_folder_bytes"], "", 'run_folder_bytes "%s"' % d)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout.strip(), r"^\d+$")
        self.assertGreaterEqual(int(p.stdout.strip()), 4096)

    def test_the_end_print_and_the_gate_call_are_in_the_script(self):
        src = script_text()
        self.assertIn('space_gate "$DIR" "$(( TOTAL * PER_SESSION ))"', src)
        self.assertIn('holds $(run_folder_bytes "$DIR") bytes', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
