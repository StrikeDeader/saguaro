"""bench/test_qfn_host_u1_check.py - qfn_host_u1_check.py over a fake engine: no card, no model.
python3 bench/test_qfn_host_u1_check.py"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qfn_host_u1_check as q  # noqa: E402

FAKE = r'''#!%s
import os, pathlib, sys, time
MODE = pathlib.Path(sys.argv[0]).with_name("mode").read_text()
a = sys.argv[1:]
if "--version" in a:
    print("saguaro-qfn 1.4 " + ("abcdef1" if MODE == "old" else "1234567")); sys.exit(0)
if "--help" in a:
    print("usage"); sys.exit(0)
if "--plan" in a or "--graph-only" in a:
    print("the plan took %%.1f ms" %% time.perf_counter()); sys.exit(1 if MODE == "exit" else 0)
sdir = pathlib.Path(a[a.index("--session-dir") + 1])
err = sys.stderr
print("loaded 40 layers in %%.2f s at 0x%%x" %% (time.perf_counter(), id(a)), file=err)
print("free %%d MiB, 77 slots" %% (os.getpid()), file=err)
if MODE == "line": print("one line more", file=err)
if MODE == "slots": print("cache 5 slots", file=err)
else: print("cache 6 slots", file=err)
err.flush()
print("READY 65536 stop", flush=True)
for line in sys.stdin:
    f = line.split()
    if f[0] == "QUIT":
        (sdir / "conv").write_text("x")
        if MODE == "crash": print("SIGSEGV", file=err); sys.exit(139)
        sys.exit(0)
    if f[0] != "BGEN": continue
    b, n, ids = int(f[1]), int(f[2]), [int(x) for x in f[3].split(",")]
    if MODE == "hang": time.sleep(60)
    if (sdir / "conv").exists() and len(ids) > 1000: print("INFO ctx_source=disk ctx_reused=1000 ctx_prompt=%%d" %% len(ids))
    print("T 5\nBADM %%d 1" %% b, flush=True)
    if MODE == "badproto": print("BT not-a-number y", flush=True)
    for i in range(n - 1):
        time.sleep(0.0011 if MODE == "slow" else 0.001)
        print("BT %%d %%d" %% (b, (sum(ids) + i + (MODE == "ids" and i == 7)) %% 1000), flush=True)
    print("BDONE %%d %%d length 1.0" %% (b, n), flush=True)
''' % sys.executable


class Compare(unittest.TestCase):
    def test_logs(self):
        old = q.clean("12:00:01 a 1.5 s\nfree 100 MiB at 0xab\nslots 6\n", {})
        self.assertEqual(q.compare_logs(old, q.clean("12:09:01 a 2.5 s\nfree 100 MiB at 0xcd\nslots 6\n", {}))[0], "PASS")
        new = q.clean("12:00:01 a 1 s\nfree 90 MiB at 0xab\nslots 6\n", {})
        self.assertEqual(q.compare_logs(old, new)[0], "FAIL")
        again = q.clean("12:00:01 a 1 s\nfree 80 MiB at 0xab\nslots 6\n", {})
        self.assertEqual(q.compare_logs(old, new, again)[0], "PASS")
        self.assertEqual(q.compare_logs(old, q.clean("a 1 s\nfree 100 MiB at 0x1\nslots 5\n", {}), again)[0], "FAIL")
        self.assertEqual(q.compare_logs(old, list(reversed(old)))[0], "LOOK")
        self.assertEqual(q.compare_logs(old, old[:2])[0], "FAIL")

    def test_ids(self):
        self.assertEqual(q.compare_ids([1, 2], [1, 2])[0], "PASS")
        self.assertIn("token 1", q.compare_ids([1, 2], [1, 3])[1])
        self.assertEqual(q.compare_ids([], [])[0], "FAIL")

    def test_speed(self):
        self.assertEqual(q.compare_speed([[100], [100.2]], [[99.5], [99.6]])[0], "PASS")
        self.assertEqual(q.compare_speed([[100], [100.2]], [[98], [98]])[0], "FAIL")
        self.assertEqual(q.compare_speed([[100], [104]], [[98], [98]])[0], "LOOK")
        self.assertEqual(q.compare_speed([[]], [[1]])[0], "LOOK")

    def test_config(self):
        cfg = {"args": ["--pack", "p", "--vision", "--session-dir", "live", "--expert-profile-save", "live", "--spec", "3"],
               "env": {"A": "1"}, "port": 8080, "api_key": "secret"}
        t = q.test_config(cfg, [0, 1], Path("/w/prof"), Path("/w/s"))
        self.assertNotIn("live", t["args"])
        self.assertNotIn("--vision", t["args"])
        self.assertNotIn("api_key", t)
        self.assertEqual(t["args"][:4], ["--pack", "p", "--spec", "3"])
        self.assertIn("--layer-split", t["args"])
        self.assertNotIn("--layer-split", q.test_config(cfg, [2], Path("p"), Path("s"))["args"])


@unittest.skipIf(os.name == "nt", "the fake engine is a script")
class Whole(unittest.TestCase):
    def run_check(self, mode, *more):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            for arm, m in (("old", "old"), ("new", mode)):
                (t / arm).mkdir()
                (t / arm / "eng").write_text(FAKE)
                (t / arm / "eng").chmod(0o755)
                (t / arm / "mode").write_text(m)
            (t / "prof").write_text("x")
            (t / "c.json").write_text(json.dumps({"args": ["--native", "m.gguf", "--expert-profile", str(t / "prof")]}))
            text = {"short": [1, 2, 3], "code": [4, 5], "long": [1] * 2000, "next": lambda p, r: p + r + [9]}
            out = io.StringIO()
            started = []
            real = subprocess.Popen

            def popen(*a, **k):
                started.append(real(*a, **k))
                return started[-1]
            with mock.patch.object(q, "prompts", lambda m: text), mock.patch.object(q, "cards_busy", lambda c: ""), \
                    mock.patch.dict(os.environ, {"SAGUARO_HOLD_DIR": str(t / "hold")}), \
                    mock.patch.object(q.subprocess, "Popen", popen), contextlib.redirect_stdout(out):
                rc = q.main(["--old", str(t / "old" / "eng"), "--new", str(t / "new" / "eng"), "--config", str(t / "c.json"),
                             "--work", str(t / "w"), *more])
            self.assertTrue(all(p.poll() is not None for p in started), "a child is still running")
            self.assertEqual(list((t / "hold").glob("*.json")), [], "the hold is given back")
            return rc, out.getvalue()

    def fails(self, out):
        return {x[5:].split(":")[0] for x in out.splitlines() if x.startswith("FAIL")}

    def test_equal(self):
        rc, out = self.run_check("same")
        self.assertEqual({x for x in self.fails(out) if "speed" not in x}, set(), out)
        self.assertIn("pair speed, two chats", out)
        self.assertIn("from disk 1000 / 1000", out)
        # (the card-free CLI modes also run on the pair set; --graph-only stays first-set only)
        for mode in ("--version", "--help", "--plan"):
            self.assertIn(f"pair cli {mode}", out)
        self.assertNotIn("pair cli --graph-only", out)
        self.assertIn("one cli --graph-only", out)

    def test_bad_protocol_is_a_clean_fail(self):
        rc, out = self.run_check("badproto", "--only", "one")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL one:", out)
        self.assertIn("spoke out of protocol", out)
        self.assertNotIn("Traceback", out)

    def test_stop_child_kills_the_process_group(self):
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            p = subprocess.Popen([sys.executable, "-c",
                                  "import subprocess,sys,time; "
                                  "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                                  f"open({str(pid_file)!r},'w').write(str(g.pid)); "
                                  "time.sleep(30)"], start_new_session=True)
            for _ in range(100):
                if pid_file.exists():
                    break
                time.sleep(0.05)
            q.stop_child(p)
            self.assertIsNotNone(p.poll())
            grandchild = int(pid_file.read_text())
            for _ in range(50):                    # the group signal lands on both; init reaps the grandchild
                try:
                    os.kill(grandchild, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild, 0)

    def test_each_failure_is_seen(self):
        for mode, want in (("ids", "one greedy, short"), ("exit", "one cli --plan"), ("line", "one load log, start 1"),
                           ("slots", "one load log, start 2"), ("crash", "one quit, new build, start 1"),
                           ("slow", "one speed, one chat")):
            with self.subTest(mode):
                rc, out = self.run_check(mode, "--only", "one")
                self.assertIn(want, self.fails(out) or out if mode != "slow" else
                              {x[5:].split(":")[0] for x in out.splitlines() if x[:4] in ("FAIL", "LOOK")}, out)
                self.assertNotEqual(rc, 0)

    def test_out_of_time(self):
        t0 = time.monotonic()
        rc, out = self.run_check("hang", "--only", "one", "--minutes", "0.1")
        self.assertEqual(rc, 1)
        self.assertIn("not finished", out)
        self.assertLess(time.monotonic() - t0, 45)


if __name__ == "__main__":
    unittest.main()
