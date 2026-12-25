"""tools/test_card_hold.py - the card hold (PLAN card-hold, tools/card_hold.py): the hold logic (live, expired, its
process gone, other cards, garbage, the holder's token), take / release, the CLI (./saguaro.sh --hold-cards /
--release-cards / --hold-status and tools/card_hold.py's own), the start path's refusal in saguaro.py before any
GPU work, and a tool's ProcessHold - released at exit, on SIGTERM, and ended at once by a killed run.  Every hold
lives in a temporary folder (SAGUARO_HOLD_DIR): the box's own is never touched.  No GPU.

    python -m unittest tools.test_card_hold
"""
import contextlib
import io
import datetime as dt
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card_hold as CH  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def at(h, m=0):
    return dt.datetime(2026, 12, 21, h, m, tzinfo=dt.timezone(dt.timedelta(hours=-8)))


class Base(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="card-hold-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.d, ignore_errors=True))
        self.hdir = self.d / "cards.hold.d"
        self.env = {CH.DIR_ENV: str(self.hdir)}
        self.file = self.hdir / "tok.json"           # (the hand-written hold of write() below)

    def held(self) -> bool:
        return bool(CH.hold_files(self.hdir))

    def only(self) -> dict:
        files = CH.hold_files(self.hdir)
        self.assertEqual(len(files), 1, files)
        return json.loads(files[0].read_text())

    def write(self, **h):
        hold = {"who": "tester", "reason": "a test", "cards": "all", "set_at": at(18).isoformat(),
                "until": at(20).isoformat(), "token": "tok", "pid": None}
        hold.update(h)
        self.hdir.mkdir(exist_ok=True)
        self.file.write_text(json.dumps(hold))


class Logic(Base):
    def test_no_file_no_hold(self):
        self.assertEqual(CH.check_start([0], env=self.env, now=at(19)), (None, []))

    def test_a_live_hold_refuses_with_who_until_and_why(self):
        self.write()
        why, notes = CH.check_start([0], env=self.env, now=at(19))
        self.assertTrue(why.startswith(f"cards held for testing by tester until {at(20).astimezone():%H:%M}"), why)
        self.assertIn(": a test", why)
        self.assertEqual(notes, [])

    def test_an_expired_hold_is_ignored_and_said(self):
        self.write()
        why, notes = CH.check_start([0], env=self.env, now=at(20, 1))
        self.assertIsNone(why)
        self.assertEqual(len(notes), 1)
        self.assertIn(f"expired at {at(20).astimezone():%H:%M}", notes[0])

    def test_other_cards_are_not_held_and_unknown_cards_are(self):
        self.write(cards=[0, 1])
        self.assertIsNotNone(CH.check_start([1, 2], env=self.env, now=at(19))[0])
        self.assertIsNone(CH.check_start([2, 3], env=self.env, now=at(19))[0])
        self.assertIsNotNone(CH.check_start(None, env=self.env, now=at(19))[0])   # a config naming no GPU

    def test_garbage_is_ignored_and_said(self):
        for text in ("not json", "[1, 2]", json.dumps({"who": "x"}), json.dumps({"until": "soon"})):
            self.hdir.mkdir(exist_ok=True)
            self.file.write_text(text)
            why, notes = CH.check_start([0], env=self.env, now=at(19))
            self.assertIsNone(why, text)
            self.assertEqual(len(notes), 1, text)
            self.assertIn("ignored", notes[0])

    def test_the_holders_token_passes(self):
        self.write(token="abc")
        self.assertIsNone(CH.check_start([0], env=dict(self.env, SAGUARO_HOLD_TOKEN="abc"), now=at(19))[0])
        self.assertIsNotNone(CH.check_start([0], env=dict(self.env, SAGUARO_HOLD_TOKEN="other"), now=at(19))[0])

    def test_a_hold_whose_process_ended_is_over(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        self.write(pid=p.pid, host=socket.gethostname())
        why, notes = CH.check_start([0], env=self.env, now=at(19))
        self.assertIsNone(why)
        self.assertIn("has ended", notes[0])
        self.write(pid=os.getpid())                   # this process runs: the hold holds
        self.assertIsNotNone(CH.check_start([0], env=self.env, now=at(19))[0])

    def test_a_reused_pid_or_a_zombie_is_no_holder(self):
        """Review M2: the hold stores its process's start time - the same pid on another process (reused after the
        holder died) or an unreaped child (os.kill(pid, 0) still answers) does not keep it live."""
        h = CH.take("mine", who="me", pid=os.getpid(), for_s=600, env=self.env)
        self.assertTrue(h["pid_start"])
        self.assertIsNotNone(CH.check_start([0], env=self.env)[0])
        CH.release(h["token"], env=self.env)
        self.write(pid=os.getpid(), host=socket.gethostname(), pid_start="1")     # another process's start
        why, notes = CH.check_start([0], env=self.env, now=at(19))
        self.assertIsNone(why)
        self.assertIn("has ended", notes[0])
        if sys.platform.startswith("linux"):
            p = subprocess.Popen([sys.executable, "-c", "pass"])
            deadline = time.time() + 20
            while not CH._zombie(p.pid) and time.time() < deadline:
                time.sleep(0.05)
            self.write(pid=p.pid, host=socket.gethostname())
            self.assertIsNone(CH.check_start([0], env=self.env, now=at(19))[0])
            p.wait()

    def test_no_hold_lasts_past_24_hours(self):
        """Review L1: a hold until 2099 (a typo, a script's bad sum) is ignored, and take refuses to write one."""
        self.write(until="2099-01-01T00:00:00-08:00")
        why, notes = CH.check_start([0], env=self.env, now=at(19))
        self.assertIsNone(why)
        self.assertIn("past 24 h", notes[0])
        self.write(set_at="2099-01-01T00:00:00-08:00", until="2099-01-01T01:00:00-08:00")   # set_at ahead
        self.assertIsNone(CH.check_start([0], env=self.env, now=at(19))[0])
        with self.assertRaises(ValueError):
            CH.take("long", who="me", for_s=25 * 3600, env=dict(self.env, **{CH.DIR_ENV: str(self.d / "x")}))

    @unittest.skipIf(os.name == "nt" or os.getuid() == 0, "POSIX, not root")
    def test_a_hold_another_account_planted_does_not_count(self):
        """Review L2: in a folder anyone can write, a hold owned by another account (not root) is ignored; in a
        root-made sticky folder (the setup's /run/saguaro) every local account's hold counts."""
        self.write()
        other = os.stat(self.file)
        fake = os.stat_result((other.st_mode, other.st_ino, other.st_dev, other.st_nlink, os.getuid() + 4242,
                               other.st_gid, other.st_size, int(time.time()), int(time.time()), int(time.time())))
        with mock.patch.object(CH.Path, "stat", lambda self_, *a, **k: fake if self_ == self.file
                               else os.stat(self_)):
            why, notes = CH.check_start([0], env=self.env, now=at(19))
        self.assertIsNone(why)
        self.assertIn("another account", notes[0])
        sticky = os.stat_result((0o41777, 1, 1, 1, 0, 0, 0, 0, 0, 0))             # root, 1777
        with mock.patch.object(CH.Path, "stat", lambda self_, *a, **k: fake if self_ == self.file
                               else sticky if self_ == self.d else os.stat(self_)):
            self.assertIsNotNone(CH.check_start([0], env=self.env, now=at(19))[0])

    def test_the_folder_setup_step(self):
        # (the step gates on os.name as well as sys.platform, and the conf path renders with the platform's own
        #  separators: the lines are built from the product's constants, the path itself pinned as posix text)
        self.assertEqual(CH.TMPFILES_CONF.as_posix(), "/etc/tmpfiles.d/saguaro.conf")
        self.assertEqual(CH.TMPFILES_LINE, "d /run/saguaro 1777 root root -")
        with mock.patch.object(CH.os, "name", "posix"), mock.patch.object(CH.sys, "platform", "linux"), \
                mock.patch.object(CH, "RUN_DIR", self.d / "nope"):
            lines = CH.folder_setup_lines()
        self.assertEqual(lines, [f"echo '{CH.TMPFILES_LINE}' | sudo tee {CH.TMPFILES_CONF}",
                                 f"sudo systemd-tmpfiles --create {CH.TMPFILES_CONF}"])
        with mock.patch.object(CH.os, "name", "posix"), mock.patch.object(CH.sys, "platform", "linux"), \
                mock.patch.object(CH, "RUN_DIR", self.d):
            self.assertEqual(CH.folder_setup_lines(), [])

    def test_windows_tries_the_replace_again_while_a_reader_has_the_file(self):
        """Review L4: a sharing violation (PermissionError) on Windows is a reader's moment, not a failed take."""
        real, fails = os.replace, [2]

        def flaky(a, b):
            if fails[0]:
                fails[0] -= 1
                raise PermissionError(13, "sharing violation")
            return real(a, b)
        with mock.patch.object(CH, "_WINDOWS", True), mock.patch.object(CH.os, "replace", flaky):
            h = CH.take("w", who="w", for_s=600, env=self.env)
        self.assertEqual(self.only()["token"], h["token"])
        fails[0] = 1
        with mock.patch.object(CH, "_WINDOWS", False), mock.patch.object(CH.os, "replace", flaky):
            with self.assertRaises(OSError):         # (elsewhere it is a real error at once; take says why)
                CH.take("w2", who="w", token=h["token"], for_s=600, env=self.env)

    def test_parse_for_and_until(self):
        self.assertEqual(CH.parse_for("2h"), 7200)
        self.assertEqual(CH.parse_for("90m"), 5400)
        self.assertEqual(CH.parse_for("1h30m"), 5400)
        self.assertEqual(CH.parse_for("45s"), 45)
        self.assertEqual(CH.parse_for("3600"), 3600)
        for bad in ("", "soon", "2d", "-1h"):
            with self.assertRaises(ValueError):
                CH.parse_for(bad)
        self.assertEqual(CH.parse_until("19:30", now=at(18)), at(19, 30))
        self.assertEqual(CH.parse_until("17:00", now=at(18)), at(17) + dt.timedelta(days=1))   # tomorrow's
        with self.assertRaises(ValueError):
            CH.parse_until("25:00", now=at(18))

    def test_cards(self):
        self.assertEqual(CH.parse_cards(None), "all")
        self.assertEqual(CH.parse_cards("all"), "all")
        self.assertEqual(CH.parse_cards("1, 0"), [0, 1])
        with self.assertRaises(ValueError):
            CH.parse_cards("x")
        self.assertEqual(CH.cards_of_config({"gpu": 2}), [2])
        self.assertEqual(CH.cards_of_config({"gpu": "0,2"}), [0, 2])
        self.assertEqual(CH.cards_of_config({"gpu": [3, 1]}), [1, 3])
        self.assertIsNone(CH.cards_of_config({}))

    def test_take_release_and_a_second_holder(self):
        h = CH.take("first", who="a", cards="0", for_s=600, env=self.env)
        self.assertEqual(self.only()["cards"], [0])
        with self.assertRaises(CH.HeldError) as cm:          # someone else, the same card
            CH.take("second", who="b", cards="0,1", env=self.env)
        self.assertIn("by a until", str(cm.exception))
        CH.take("renew", who="a", cards="0", token=h["token"], env=self.env)   # the same token renews
        self.assertEqual(CH.release("not-the-token", env=self.env), [])        # a tool never ends another's
        self.assertTrue(self.held())
        self.assertEqual([g["who"] for g in CH.release(h["token"], env=self.env)], ["a"])
        self.assertFalse(self.held())

    def test_two_holds_on_disjoint_cards_stand_side_by_side(self):
        """Review H1: mangonel's 2+2 - a second test's hold on 2,3 must not erase the first's on 0,1, and each test
        ends only its own."""
        a = CH.take("pair A", who="a", cards="0,1", for_s=600, env=self.env)
        b = CH.take("pair B", who="b", cards="2,3", for_s=600, env=self.env)
        self.assertIn("by a until", CH.check_start([0], env=self.env)[0])
        self.assertIn("by b until", CH.check_start([3], env=self.env)[0])
        self.assertEqual(len(CH.hold_files(self.hdir)), 2)
        self.assertEqual([g["who"] for g in CH.release(a["token"], env=self.env)], ["a"])
        self.assertIsNone(CH.check_start([0], env=self.env)[0])
        self.assertIn("by b until", CH.check_start([2], env=self.env)[0])   # B's hold is still there
        with self.assertRaises(CH.HeldError):                               # and still guards its cards
            CH.take("C", who="c", cards="3", env=self.env)
        CH.release(b["token"], env=self.env)
        self.assertFalse(self.held())

    def test_two_takes_at_once_cannot_both_win(self):
        """Review M1: the check and the write are one step - two tools taking card 0 together, one gets HeldError."""
        import threading
        real = CH.live_holds

        def slow(*a, **k):
            got = real(*a, **k)
            time.sleep(0.3)                          # (the window between the check and the write)
            return got
        results = []

        def one(name):
            try:
                CH.take(name, who=name, cards="0", for_s=600, env=self.env)
                results.append("held")
            except CH.HeldError:
                results.append("refused")
        with mock.patch.object(CH, "live_holds", slow):
            ts = [threading.Thread(target=one, args=(n,)) for n in ("x", "y")]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        self.assertEqual(sorted(results), ["held", "refused"])
        self.assertEqual(len(CH.hold_files(self.hdir)), 1)

    def test_release_all_reports_a_hold_it_cannot_remove(self):
        """Review R1: --release-cards without a token died on another account's file in the sticky folder; it
        ends what it can and says how to end the rest."""
        a = CH.take("mine", who="me", cards="0", for_s=600, env=self.env)
        b = CH.take("theirs", who="other", cards="1", for_s=600, env=self.env)
        real = Path.unlink

        def unlink(self_, *k, **kw):
            if self_.name == f"{b['token']}.json":
                raise PermissionError(1, "Operation not permitted")
            return real(self_, *k, **kw)
        with mock.patch.object(Path, "unlink", unlink):
            gone = CH.release(None, env=self.env)
        by = {g["who"]: g for g in gone}
        self.assertNotIn("_error", by["me"])
        self.assertIn("sudo rm", by["other"]["_error"])
        self.assertEqual([p.name for p in CH.hold_files(self.hdir)], [f"{b['token']}.json"])
        del a

    @unittest.skipIf(os.name == "nt", "POSIX-only: on Windows the holds live under ProgramData and "
                     "fallback_note returns None by design")
    def test_a_hold_in_the_tmp_folder_says_whom_it_binds(self):
        """Review R2: on the /tmp fallback a hold binds only this account's and root's starts: said when it is
        taken and in --hold-status; a hold elsewhere says nothing."""
        with mock.patch.object(CH, "TMP_BASE", Path(self.hdir).parent):
            h = CH.take("tmp", who="me", cards="0", for_s=600, env=self.env)
            self.assertIn("binds only starts by", CH.fallback_note(h["_path"]))
            self.assertTrue(any("warning:" in l and "binds only" in l for l in CH.status_lines(self.env)))
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.dict(os.environ, self.env):
                CH.main(["take", "--reason", "cli", "--cards", "1", "--for", "10m"])
            self.assertIn("warning: this hold is in", err.getvalue())
        self.assertIsNone(CH.fallback_note(h["_path"]))
        self.assertFalse(any("warning:" in l for l in CH.status_lines(self.env)))

    def test_the_default_paths(self):
        # (the /tmp folders compared as posix text: on a Windows run the product's paths are WindowsPath, and
        #  as_posix renders the one text both platforms agree on)
        with mock.patch.object(CH.os, "name", "posix"), mock.patch.object(CH.sys, "platform", "linux"):
            with mock.patch.object(CH, "RUN_DIR", self.d / "run-saguaro"):          # (no /run/saguaro: /tmp)
                self.assertEqual([p.as_posix() for p in CH.hold_dirs({})], ["/tmp/saguaro/cards.hold.d"])
                (self.d / "run-saguaro").mkdir()                                   # (set up: it alone, review L2)
                self.assertEqual(CH.hold_dirs({}), [self.d / "run-saguaro" / "cards.hold.d"])
        with mock.patch.object(CH.os, "name", "posix"), mock.patch.object(CH.sys, "platform", "darwin"):
            self.assertEqual([p.as_posix() for p in CH.hold_dirs({})], ["/tmp/saguaro/cards.hold.d"])
        self.assertEqual(CH.hold_dirs(self.env), [CH.Path(self.env[CH.DIR_ENV])])  # (the env's folder, the product's own Path)

    def test_asker_words(self):
        w = CH.asker_words({"User-Agent": "opencode/1.0", "X-Title": "my agent", "X-Forwarded-For": "10.0.0.5"},
                           "127.0.0.1")
        self.assertEqual(w, "from 10.0.0.5 via 127.0.0.1 (User-Agent 'opencode/1.0', X-Title 'my agent')")
        self.assertEqual(CH.asker_words({}, "192.168.1.2"), "from 192.168.1.2")


HOLDER = """
import sys, time
sys.path.insert(0, sys.argv[1])
import card_hold as CH
h = CH.ProcessHold("holder", "a test run", cards="all", timeout_s=60)
h.take()
print("held", flush=True)
time.sleep(60)
"""


class Docs(unittest.TestCase):
    def test_the_documented_unit_does_not_retry_a_held_start(self):
        """Review M3: Restart=on-failure retried a refused start (exit 75) into systemd's start limit - the unit
        failed for good; the unit SETUP.md gives carries RestartPreventExitStatus=<EXIT_HELD>."""
        unit = (ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8").split("\n[Service]\n", 1)[1].split("```", 1)[0]
        self.assertIn("Restart=on-failure", unit)
        self.assertIn(f"RestartPreventExitStatus={CH.EXIT_HELD}", unit)

    def test_the_guard_example_pins_the_device_order(self):
        """Review R5: CUDA numbers GPUs fastest first, nvidia-smi by PCI bus - the guard example sets PCI_BUS_ID."""
        using = (ROOT / "docs" / "USING.md").read_text(encoding="utf-8")
        line = next(l for l in using.splitlines() if "card_hold.py guard --cards" in l)
        self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=", line)


class Tools(Base):
    def holder(self):
        p = subprocess.Popen([sys.executable, "-c", HOLDER, str(ROOT / "tools")], stdout=subprocess.PIPE,
                             env=dict(os.environ, **self.env), text=True)
        self.addCleanup(lambda: (p.kill(), p.wait(), p.stdout.close()))
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    def test_a_killed_run_ends_its_hold_at_once(self):
        p = self.holder()
        self.assertIsNotNone(CH.check_start([0], env=self.env)[0])
        p.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))   # (Windows has no SIGKILL - SIGTERM ends it as hard)
        p.wait()
        why, notes = CH.check_start([0], env=self.env)
        self.assertIsNone(why)                        # no atexit ran - the pid check ends it
        self.assertIn("has ended", notes[0])

    @unittest.skipIf(os.name == "nt", "SIGTERM")
    def test_sigterm_releases_the_hold(self):
        p = self.holder()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=20)
        self.assertFalse(self.held())

    def test_the_expiry_is_the_timeout_plus_15_minutes(self):
        with mock.patch.dict(os.environ, self.env):
            os.environ.pop(CH.TOKEN_ENV, None)
            h = CH.ProcessHold("tool", "why", timeout_s=600)
            got = h.take()
            self.addCleanup(h.release)
            span = (CH._parse_time(got["until"]) - CH._parse_time(got["set_at"])).total_seconds()
            self.assertAlmostEqual(span, 600 + 15 * 60, delta=2)
            self.assertEqual(got["pid"], os.getpid())
            self.assertEqual(os.environ[CH.TOKEN_ENV], got["token"])   # the tool's children pass
            inner = CH.ProcessHold("nested", "inner")                 # a nested tool uses the parent's hold
            self.assertEqual(inner.take()["token"], got["token"])
            inner.release()
            self.assertTrue(self.held())                       # ... and never releases it
            h.release()
            self.assertFalse(self.held())

    def test_cover_widens_the_runs_own_hold(self):
        with mock.patch.dict(os.environ, self.env):
            os.environ.pop(CH.TOKEN_ENV, None)
            h = CH.ProcessHold("tool", "why", cards=[0])
            self.addCleanup(h.release)
            h.take()
            h.cover([2])
            self.assertEqual(self.only()["cards"], [0, 2])
            h.cover(None)
            self.assertEqual(self.only()["cards"], "all")

    def test_guard_and_check_for_starts_that_are_not_saguaro(self):
        """Review H2.1: `card_hold.py guard --cards N -- CMD` refuses (75, the line on stderr, CMD never runs) while
        a hold covers N and exec's CMD otherwise; `check` is the same answer for a shell line."""
        env = dict(os.environ, **self.env)
        env.pop(CH.TOKEN_ENV, None)
        marker = self.d / "ran"
        cmd = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x'); raise SystemExit(7)"]
        tool = [sys.executable, str(ROOT / "tools" / "card_hold.py")]
        run = lambda *a, **k: subprocess.run(tool + list(a), capture_output=True, text=True,  # noqa: E731
                                             env=dict(env, **k), timeout=60)
        CH.take("a test", who="tester", cards="3", for_s=600, env=self.env)
        r = run("guard", "--cards", "3", "--", *cmd)
        self.assertEqual(r.returncode, CH.EXIT_HELD, r.stderr)
        self.assertIn("does not start: cards held for testing by tester", r.stderr)
        self.assertFalse(marker.exists())
        r = run("guard", "--", *cmd, CUDA_VISIBLE_DEVICES="3")               # (the cards from the env)
        self.assertEqual(r.returncode, CH.EXIT_HELD)
        r = run("guard", "--cards", "1", "--", *cmd)                         # (another card: it runs, exec'd)
        self.assertEqual(r.returncode, 7, r.stderr)
        self.assertTrue(marker.exists())
        cfg = self.d / "c.json"
        cfg.write_text(json.dumps({"gpu": [2, 3]}))
        self.assertEqual(run("check", "--config", str(cfg)).returncode, CH.EXIT_HELD)
        cfg.write_text(json.dumps({"gpu": 0}))
        self.assertEqual(run("check", "--config", str(cfg)).returncode, 0)
        self.assertEqual(run("check").returncode, CH.EXIT_HELD)              # (no cards named: all)

    def test_the_module_cli(self):
        env = dict(os.environ, **self.env)
        env.pop(CH.TOKEN_ENV, None)
        run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools" / "card_hold.py"), *a],  # noqa: E731
                                        capture_output=True, text=True, env=env, timeout=60)
        r = run("take", "--reason", "shell test", "--who", "sh", "--cards", "1", "--for", "10m")
        self.assertEqual(r.returncode, 0, r.stderr)
        tok = r.stdout.strip()
        self.assertEqual(self.only()["token"], tok)
        r2 = run("take", "--reason", "another", "--who", "sh2")
        self.assertEqual(r2.returncode, 1)
        self.assertIn("could not hold the cards: cards held for testing by sh", r2.stderr)
        self.assertIn("cards held for testing by sh", run("status").stdout)
        run("release", "--token", tok)
        self.assertFalse(self.held())


class SaguaroCli(Base):
    """./saguaro.sh's --hold-cards / --release-cards / --hold-status and its production start's refusal (saguaro.py
    run with this Python: the flags return before the venv hop)."""

    def saguaro(self, *args, extra_env=None):
        env = dict(os.environ, **self.env, SAGUARO_SH="1", **(extra_env or {}))
        env.pop(CH.TOKEN_ENV, None)
        return subprocess.run([sys.executable, str(ROOT / "saguaro.py"), *args], capture_output=True, text=True,
                              env=env, cwd=str(ROOT), timeout=120)

    def test_hold_status_release(self):
        r = self.saguaro("--hold-cards", "Q6 A/B", "--cards", "0,1", "--for", "2h", "--who", "manager")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("cards held: GPUs 0,1 for manager until", r.stdout)
        tok = r.stdout.strip().splitlines()[-1]
        self.assertTrue(tok.startswith(CH.TOKEN_ENV + "="), tok)
        h = self.only()
        self.assertEqual((h["who"], h["reason"], h["cards"]), ("manager", "Q6 A/B", [0, 1]))
        span = (CH._parse_time(h["until"]) - CH._parse_time(h["set_at"])).total_seconds()
        self.assertAlmostEqual(span, 7200, delta=5)
        st = self.saguaro("--hold-status")
        self.assertIn("cards held for testing by manager", st.stdout)
        again = self.saguaro("--hold-cards", "mine", "--cards", "1")
        self.assertEqual(again.returncode, 1)
        self.assertIn("cards held for testing by manager", again.stderr)
        rel = self.saguaro("--release-cards")
        self.assertIn("card hold ended: manager", rel.stdout)
        self.assertFalse(self.held())
        self.assertIn("no card hold", self.saguaro("--hold-status").stdout)

    def test_the_setup_step_says_a_tmp_hold_stops_counting(self):
        """Review R6: after the setup makes /run/saguaro a hold still in /tmp is not seen any more - the step says so."""
        code = ("import sys; sys.path[:0] = [%r, %r]\nimport saguaro\n"
                "saguaro.CH.folder_setup_lines = lambda: ['echo x']\nsaguaro.card_hold_folder_step()"
                % (str(ROOT), str(ROOT / "tools")))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=120,
                           env=dict(os.environ, **self.env))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("stops counting", r.stdout + r.stderr)

    def test_bad_flags(self):
        self.assertNotEqual(self.saguaro("--cards", "0").returncode, 0)          # without --hold-cards
        r = self.saguaro("--hold-cards", "x", "--until", "12:00", "--for", "1h")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("one or the other", r.stderr)
        self.assertFalse(self.held())

    def test_a_held_production_start_refuses_before_any_gpu_work(self):
        cfg = self.d / "saguaro-test.json"
        marker = self.d / "engine-ran"
        cfg.write_text(json.dumps({"exe": str(self.d / "nothing"), "args": [], "gpu": 1,
                                   "model_name": "test", "port": 18999}))
        CH.take("a test", who="tester", cards="1", for_s=600, env=self.env)
        t0 = time.monotonic()
        r = self.saguaro("--config", str(cfg), "--yes", "--plain")
        self.assertEqual(r.returncode, CH.EXIT_HELD, r.stdout + r.stderr)
        self.assertLess(time.monotonic() - t0, 60)
        self.assertIn("Saguaro does not start: cards held for testing by tester until", r.stderr)
        self.assertFalse(marker.exists())
        self.assertNotIn("nvidia-smi", r.stdout)


MODULE_ISOLATION = """
import importlib, json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[3])
import card_hold as CH
os.environ[CH.DIR_ENV] = sys.argv[1]
os.environ.pop(CH.TOKEN_ENV, None)
why, _ = CH.check_start(None)
assert why, "the live hold must refuse while the machine's folder is the hold folder"
m = importlib.import_module(sys.argv[4])
m.setUpModule()
mine = CH.hold_dirs()
assert mine == [Path(os.environ[CH.DIR_ENV])], mine
assert mine[0] != Path(sys.argv[1]), mine
assert not list(mine[0].glob("*.json")), "the module's own folder must start empty"
why, _ = CH.check_start(None)
assert why is None, "the module's own folder must not see the machine's hold"
print("OK")
"""


class ModuleHoldIsolation(unittest.TestCase):
    """tests-ignore-card-hold: the tool test modules that reach a card hold - the setup's own start
    (card_hold_refusal -> check_start) and --bench's ProcessHold - went red while a hold was live on the machine,
    and their own holds landed in the machine's folder.  Each now runs with an empty SAGUARO_HOLD_DIR of its own
    (the pattern tools/test_maya_hip.py already used; test_setup_dash's copy of it is on an unmerged line).  The
    modules' own setUpModule runs here in a child process over a live hold in the folder SAGUARO_HOLD_DIR names:
    the child's holds go to another, empty folder, and the machine's hold stays unseen and untouched.  No card,
    no GPU."""

    MODULES = ("test_setup_tui", "test_maya_models", "test_maya_hip", "test_maya_bench_compare")

    def test_each_module_isolates_its_holds_from_a_live_machine_hold(self):
        now = dt.datetime.now().astimezone()
        with tempfile.TemporaryDirectory() as d:
            machine = Path(d) / "cards.hold.d"
            machine.mkdir()
            hold = machine / "machine1.json"
            hold.write_text(json.dumps({"who": "the machine's own", "reason": "a card is busy", "cards": "all",
                                        "set_at": now.isoformat(),
                                        "until": (now + dt.timedelta(hours=1)).isoformat(),
                                        "token": "machine1", "pid": None}))
            for name in self.MODULES:
                with self.subTest(name):
                    r = subprocess.run([sys.executable, "-c", MODULE_ISOLATION, str(machine), str(ROOT),
                                        str(ROOT / "tools"), name],
                                       capture_output=True, text=True, timeout=300)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(r.stdout.strip().splitlines()[-1], "OK")
            self.assertTrue(hold.exists())            # (the machine's hold: read by nobody, removed by nobody)


if __name__ == "__main__":
    unittest.main()
