"""serve/test_qfn_session_tmp_clean.py - issue #1 item 4: servers killed during testing left hidden half-written
.*.tmp files in the session dir (~10 GB on the reporter's box): the conversation writer writes
".<name>.<hex>.tmp" first and the session log "<name>.<hex>.tmp", renaming into place only on success, and
the session-dir scan reads .session / .session.log only - nothing ever reclaimed the tmp ones.  At every
engine start clean_stale_session_tmp removes the *.tmp files, older than this server process started that no
process holds open, and prints the line saying what it freed.  Temp folders and planted files, no GPU, no
engine process (one test walks the engine's start path to the call with the spawn itself made to fail).

    python -m unittest serve.test_qfn_session_tmp_clean -v
"""
from __future__ import annotations
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.qfn_engine import StrataEngine, _open_paths_in, clean_stale_session_tmp


class CleanStaleTmp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(self._rm)

    def _rm(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def plant(self, name: str, age_s: float = 3600.0, size: int = 1024) -> Path:
        p = self.dir / name
        p.write_bytes(b"x" * size)
        t = time.time() - age_s
        os.utime(p, (t, t))
        return p

    def test_both_tmp_families_old_goes_new_stays(self):
        old_hidden = self.plant(".0a3f9c1b2d4e5f60.9f1e2c.tmp")            # (conversation_file.cpp's form)
        old_log = self.plant("1234abcd.session.log.77aa11.tmp", size=4096)  # (session_log.cpp's form)
        old_plain = self.plant("keep.tmp", size=2048)                       # (any *.tmp: same rule)
        newer = self.plant(".new.tmp", age_s=5)                             # (this run's engine: younger than the start)
        session = self.plant("0a3f9c1b2d4e5f60.session", age_s=7200, size=8192)   # (never a tmp: stays)
        freed = clean_stale_session_tmp(self.dir, started=time.time() - 60)
        self.assertFalse(any(p.exists() for p in (old_hidden, old_log, old_plain)))
        self.assertTrue(newer.exists() and session.exists())
        self.assertEqual(freed, 1024 + 4096 + 2048)

    def test_one_line_says_what_was_freed(self):
        self.plant(".a.tmp", size=5 * 1024 ** 3 // 2)                       # (7.5 GiB)
        said = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: said.append(" ".join(map(str, a)))):
            freed = clean_stale_session_tmp(self.dir, started=time.time() - 60)
        self.assertEqual(freed, 5 * 1024 ** 3 // 2)
        self.assertEqual(len(said), 1)
        self.assertIn("cleaned 1 of 1 .tmp files, older than this server's start", said[0])
        self.assertIn("GB freed", said[0])
        self.assertIn(str(self.dir), said[0])

    def test_the_line_names_the_found_and_cleaned_counts(self):
        self.plant(".old1.tmp")
        self.plant(".old2.tmp")
        self.plant(".new.tmp", age_s=5)
        said = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: said.append(" ".join(map(str, a)))):
            clean_stale_session_tmp(self.dir, started=time.time() - 60)
        self.assertEqual(len(said), 1)
        self.assertIn("cleaned 2 of 3 .tmp files, older than this server's start", said[0])

    def test_a_file_held_open_by_another_process_stays(self):
        held = self.plant(".held.tmp")
        with mock.patch("serve.qfn_engine._open_paths_in", return_value={os.path.realpath(str(held))}):
            clean_stale_session_tmp(self.dir, started=time.time() - 60)
        self.assertTrue(held.exists())

    @unittest.skipUnless(Path("/proc").is_dir(), "the open-file scan is the /proc one (Linux)")
    def test_the_open_check_finds_another_process_holding_the_file(self):
        """_open_paths_in is the /proc fd scan; this process is skipped by it (a session dir's writer is
        another process), so the proof is a live holder: a shell that keeps the planted file as fd 9."""
        import subprocess
        p = self.plant(".child.tmp")
        holder = subprocess.Popen(["/bin/sh", "-c", f'exec 9<"{p}" && echo $$ && sleep 5'],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            pid = int(holder.stdout.readline().strip())
            self.assertGreater(pid, 0)                    # (the holder is up and holding)
            held = _open_paths_in(self.dir)               # (the real scan sees its fd 9)
            self.assertIn(os.path.realpath(str(p)), held)
        finally:
            holder.terminate()
            holder.wait(timeout=5)

    def test_a_missing_dir_answers_zero(self):
        self.assertEqual(clean_stale_session_tmp(self.dir / "not-here", started=time.time()), 0)
        self.assertEqual(clean_stale_session_tmp(self.dir, started=time.time()), 0)   # (empty dir: no line, no work)


class EngineStartCallsIt(unittest.TestCase):
    """the start path: StrataEngine spawns nothing real here (the spawn is made to fail), but the session-dir
    sweep runs first - it is the first thing after end_leftover_engines, before the process is visible."""

    def test_session_dir_on_the_args_is_swept_before_the_spawn(self):
        d = tempfile.mkdtemp()
        try:
            with mock.patch("serve.qfn_engine.clean_stale_session_tmp") as clean, \
                    mock.patch("serve.qfn_engine.end_leftover_engines"), \
                    mock.patch("serve.qfn_engine.popen", side_effect=OSError("never spawns")):
                with self.assertRaises(OSError):
                    StrataEngine("fake-strata-exe", ["--session-dir", d, "--max-context", "1024"], log=None)
            clean.assert_called_once_with(d)
        finally:
            import shutil
            shutil.rmtree(d, ignore_errors=True)

    def test_no_session_dir_no_sweep(self):
        with mock.patch("serve.qfn_engine.clean_stale_session_tmp") as clean, \
                mock.patch("serve.qfn_engine.end_leftover_engines"), \
                mock.patch("serve.qfn_engine.popen", side_effect=OSError("never spawns")):
            with self.assertRaises(OSError):
                StrataEngine("fake-strata-exe", ["--max-context", "1024"], log=None)
        clean.assert_not_called()

    def test_lazy_engines_defer_it(self):
        """a lazy replica's engine: nothing swept at construction (the sweep belongs to the start)."""
        with mock.patch("serve.qfn_engine.clean_stale_session_tmp") as clean:
            eng = StrataEngine("fake-strata-exe", ["--session-dir", "/tmp-none", "--max-context", "1024"],
                               lazy=True)
        clean.assert_not_called()
        self.assertTrue(eng.unloaded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
