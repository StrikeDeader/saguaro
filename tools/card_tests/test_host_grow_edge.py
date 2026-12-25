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


class RamGave(unittest.TestCase):
    """The plan's part-E item: the idle conversation's RAM is only ONE right way out - the held turn captures, the
    untaken pre-reads and the PLE row cache give the growing conversation's K/V its RAM back too.  ram_gave names
    the ways a made-up log says gave, so part_a / E passes on any of them (with the answer past the edge) and fails
    only when nothing gave.  Pure - no card, no engine, made-up logs."""

    def test_each_way_out_is_named(self):
        # (the idle conversation: its own line - "parks its")
        self.assertEqual(H.ram_gave("saguaro batch: no RAM to pin: idle slot 0 parks its 512 tokens and gives "
                                    "its pinned RAM to another conversation"),
                         ["the idle conversation"])
        # (the KV-streaming grow path's idle_host_ram line: the held turn captures and the untaken pre-reads)
        self.assertEqual(H.ram_gave("saguaro: KV streaming: the park pool gives 1.00 GiB of idle blocks back to a "
                                    "growing conversation's K/V, the held turn captures 2.00, the untaken pre-reads "
                                    "3.00 (6.00 GiB of RAM came back)"),
                         ["the held turn", "the pre-reads"])
        # (the serve loop's structured line names them too)
        self.assertEqual(H.ram_gave("saguaro serve: mem.host_give{step=idle_host_ram,bytes=6442450944,"
                                    "note=held turn captures, untaken pre-reads and idle park blocks}"),
                         ["the held turn", "the pre-reads"])
        # (the PLE row cache's own give line)
        self.assertEqual(H.ram_gave("saguaro: KV streaming: the PLE row cache gives 5.00 MiB back to a growing "
                                    "conversation's K/V (100 -> 50 rows; its rows re-read from the table)"),
                         ["the PLE rows"])

    def test_nothing_giving_is_empty_so_the_part_fails(self):
        self.assertEqual(H.ram_gave("saguaro batch: the host copy may not grow"), [])
        self.assertEqual(H.ram_gave("slot 0 waits at 131063 tokens"), [])
        self.assertEqual(H.ram_gave(""), [])


if __name__ == "__main__":
    unittest.main()
