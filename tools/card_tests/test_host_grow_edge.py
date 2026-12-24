"""tools/card_tests/test_host_grow_edge.py - the host-grow edge card test's own parts, no card: the RAM helper is gone
with its parent, the dry run starts nothing, and the log checks see the old engine's words."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import host_grow_edge as H         # noqa: E402


@unittest.skipUnless(sys.platform.startswith("linux"), "the card test's helper is Linux's")
class HostGrowEdge(unittest.TestCase):
    def test_the_ram_helper_ends_with_its_parent(self):
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); import host_grow_edge as h; r = h.RamHold(1, 64); "
                "r.__enter__(); print('pid', r.proc.pid, flush=True); time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-c", code, str(HERE)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        pid = next(int(ln.split()[1]) for ln in p.stdout if ln.startswith("pid"))
        p.kill()                                     # (no handler of the script runs)
        p.wait()
        end = time.monotonic() + 10
        while os.path.exists(f"/proc/{pid}") and time.monotonic() < end:
            time.sleep(0.1)
        self.assertFalse(os.path.exists(f"/proc/{pid}"))

    def test_the_dry_run_starts_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "m.json"
            cfg.write_text(json.dumps({"exe": "/x/saguaro-qfn", "port": 8080, "args": ["--max-context", "1048576"]}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ok = H.main(["x", str(cfg), "--port", "8093", "--out", f"{d}/out", "--dry-run"])
                live = H.main(["x", str(cfg), "--port", "8080", "--out", f"{d}/out", "--dry-run"])
            self.assertEqual((ok, live), (0, 1), out.getvalue())
            self.assertFalse((Path(d) / "out").exists())

    def test_the_faults_in_a_log(self):
        self.assertEqual(H.common_faults("slot 0 waits at 131063 tokens", 90), [])
        self.assertTrue(H.common_faults("verify: slot 1's host copy is not backed for the window's rows", 90))
        self.assertTrue(H.common_faults("the host copy may not grow\n" * 900, 60))


if __name__ == "__main__":
    unittest.main()
