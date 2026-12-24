"""serve/test_slot_files.py - POST /slots/<id>?action=save|restore {"filename": NAME} (llama-server's disk-session
API; the server half of Strata PR #9483): the lines a save / restore sends the engine's session_file, the refusals
and the status codes, on a stand-in engine.  The engine itself (SAVE / RESTORE in engines/qfn's generate.cpp, whose
files open O_NOFOLLOW) needs a GPU: the manager's card run.

    python -m unittest serve.test_slot_files
"""
from __future__ import annotations

import json
import shutil
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve.server as SV                                              # noqa: E402
from serve import qfn_engine as QE                                     # noqa: E402
from serve.frontend import ChatTemplate                                # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve     # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine(MockEngine):
    """The mock engine plus the QFN driver's session_file (serve/qfn_engine.py): it records the line a save /
    restore sends and answers what the test tells it to - `refuse`: a SessionRefused kind the engine refuses with
    (`published`: the new file already replaced the old one), `died`: the engine ended mid-exchange."""

    def __init__(self, tok, files=True, batch=0):
        super().__init__(tok, "hi", max_context=4096)
        self.batch = batch
        self.sent: list[str] = []
        self.refuse = None
        self.published = False
        self.died = False
        if files:
            self.session_file = self._session_file

    def _session_file(self, action, path):
        self.sent.append(("SAVE" if action == "save" else "RESTORE") + " " + path)
        if self.died:
            raise QE.EngineDied("the engine stopped unexpectedly (exit code None)")
        if self.refuse:
            raise QE.SessionRefused(self.refuse, "no", self.published)
        return {"tokens": 40, "bytes": 1234, "ms": 1.5}


class SlotFiles(unittest.TestCase):
    """The server on the stand-in engine, its save folder under scratch/ (the repo's own temp place)."""

    def start(self, files=True, batch=0, save_path=True):
        self.d = ROOT / "scratch" / "test-slot-files"
        shutil.rmtree(self.d, ignore_errors=True)
        self.d.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        tok = ByteTokenizer()
        self.engine = FakeEngine(tok, files=files, batch=batch)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.svc.slot_save_path = str(self.d) if save_path else None
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, slot, action, name="a.bin", body=None, raw=None):
        data = raw if raw is not None else json.dumps(body if body is not None else {"filename": name}).encode()
        req = urllib.request.Request(f"{self.base}/slots/{slot}?action={action}", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_a_round_trip(self):
        self.start()
        s, b = self.post("0", "save")
        self.assertEqual((s, b), (200, {"id_slot": 0, "filename": "a.bin", "n_saved": 40, "n_written": 1234,
                                        "timings": {"save_ms": 1.5}}))
        self.assertEqual(self.engine.sent, [f"SAVE {self.d / 'a.bin'}"])
        (self.d / "a.bin").write_bytes(b"x")
        s, b = self.post("0", "restore")
        self.assertEqual((s, b), (200, {"id_slot": 0, "filename": "a.bin", "n_restored": 40, "n_read": 1234,
                                        "timings": {"restore_ms": 1.5}}))
        self.assertEqual(self.engine.sent[-1], f"RESTORE {self.d / 'a.bin'}")

    def test_auto_is_the_one_slot(self):
        self.start()
        s, b = self.post("auto", "save")
        self.assertEqual((s, b["id_slot"]), (200, 0))
        self.assertEqual(len(self.engine.sent), 1)

    def test_off_without_the_save_folder(self):
        self.start(save_path=False)
        s, b = self.post("0", "save")
        self.assertEqual(s, 501)
        self.assertIn("--slot-save-path", b["error"]["message"])   # the fix is the server's own switch
        self.assertEqual(self.engine.sent, [])

    def test_an_engine_without_session_files_is_never_sent_the_line(self):
        self.start(files=False)
        for slot in ("0", "auto"):
            s, b = self.post(slot, "save")
            self.assertEqual(s, 501)
            self.assertIn("this engine", b["error"]["message"])    # the fix is the engine, not --slot-save-path
        self.assertEqual(self.engine.sent, [])

    def test_parallel_requests_are_refused(self):
        self.start(batch=2)
        for slot in ("0", "auto"):
            for action in ("save", "restore"):
                s, b = self.post(slot, action, name="a.bin")
                self.assertEqual(s, 501, (slot, action))
                self.assertIn("parallel", b["error"]["message"])
        self.assertEqual(self.engine.sent, [])

    def test_the_slot_must_be_zero_or_auto(self):
        self.start()
        for slot in ("1", "-1", "x"):
            self.assertEqual(self.post(slot, "save")[0], 400, slot)
        self.assertIn(self.post("", "save")[0], (400, 404))     # (/slots/ strips to /slots: the 404's route)
        self.assertEqual(self.engine.sent, [])

    def test_the_action_must_be_save_or_restore(self):
        self.start()
        for action in ("delete", "", "Save"):
            self.assertEqual(self.post("0", action)[0], 400, action)
        self.assertEqual(self.engine.sent, [])

    def test_the_filename_is_a_plain_name(self):
        self.start()
        (self.d / "a.bin").write_bytes(b"x")
        for name in (None, "", 5, ".", "..", "../x", "a/b", "a\\b", "a\0b", "x" * 256, "a\nb",
                     "会" * 86,          # 258 UTF-8 bytes: the limit counts bytes, not characters
                     "会" * 255):        # the review's case: 255 characters are 765 bytes
            body = {} if name is None else {"filename": name}
            self.assertEqual(self.post("0", "restore", body=body)[0], 400, repr(name))
        self.assertEqual(self.post("0", "restore", name="会" * 85)[0], 404)   # exactly 255 bytes: past the check
        self.assertEqual(self.engine.sent, [])

    def test_a_missing_file_is_404_and_never_reaches_the_engine(self):
        self.start()
        s, b = self.post("0", "restore", name="nope.bin")
        self.assertEqual((s, b["error"]["message"]), (404, "no session file nope.bin"))
        self.assertEqual(self.engine.sent, [])

    def test_a_refusal_maps_to_its_code_and_says_when_published(self):
        self.start()
        for kind, code in (("invalid", 400), ("storage", 507), ("memory", 503), ("io", 500)):
            self.engine.refuse = kind
            self.assertEqual(self.post("0", "save")[0], code, kind)
        self.engine.refuse, self.engine.published = "io", True
        s, b = self.post("0", "save")
        self.assertEqual((s, b["error"]["published"]), (500, True))
        self.engine.refuse, self.engine.published = None, False
        self.assertEqual(self.post("0", "save")[0], 200)          # the refusal freed the FIFO again

    def test_a_dead_engine_is_503(self):
        self.start()
        self.engine.died = True
        s, b = self.post("0", "save")
        self.assertEqual(s, 503)
        self.assertIn("restarts", b["error"]["message"])

    def test_a_closed_engine_is_503_not_400(self):
        """An idle unload or /models/unload ended the engine while the server serves (close(): proc = None): a save
        / restore answers the dead engine's 503 ("the next request restarts it"), never the 400 a write to
        proc = None would raise.  The real QFN driver, lazy - nothing is spawned (the review's probe:
        scratch/review_unloaded_probe.py)."""
        engine = QE.StrataEngine("/nonexistent/engine", ["--max-context", "4096"], lazy=True)
        self.assertFalse(engine.alive())
        d = ROOT / "scratch" / "test-slot-files-closed"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "a.bin").write_bytes(b"x")                   # the restore's 404 gate passes: the guard sits behind it
        tok = ByteTokenizer()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        svc.slot_save_path = str(d)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        for action in ("save", "restore"):
            s, b = self.post("0", action)
            self.assertEqual(s, 503, action)
            self.assertIn("restarts", b["error"]["message"], action)

    def test_a_busy_engine_is_waited_for_then_503(self):
        self.start()
        self.assertTrue(self.svc.fifo.acquire())
        try:
            with mock.patch.object(SV, "SLOT_FILE_WAIT_S", 0.2):
                s, b = self.post("0", "save")
            self.assertEqual(s, 503)
            self.assertIn("still running", b["error"]["message"])
            self.assertEqual(self.engine.sent, [])
        finally:
            self.svc.fifo.release()
        self.assertEqual(self.post("0", "save")[0], 200)

    def test_a_body_that_is_not_a_json_object(self):
        self.start()
        for raw in (b"not json", b"[1, 2]", b'"x"'):
            self.assertEqual(self.post("0", "save", raw=raw)[0], 400, raw)
        self.assertEqual(self.engine.sent, [])


if __name__ == "__main__":
    unittest.main()