"""setup.py's downloads: a damaged zip is never kept as done, a git checkout is never deleted, and a dead pin or a
stalled connection stops the download fast and clearly (#4).

    python -m unittest tools.test_setup_download -v
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import setup as S  # noqa: E402


class LlamaCppSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "third_party").mkdir()
        self.root_patch = patch.object(S, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.tmp.cleanup()

    def test_a_cut_zip_is_removed_with_its_done_mark(self):
        def cut(url, dst, what=None):            # a server that ended early with no Content-Length
            dst.write_bytes(b"PK\x03\x04 not a whole zip")
            S.mark(dst)
        with patch.object(S, "download", cut), patch.object(S, "say"), self.assertRaises(SystemExit):
            S.get_llama_cpp()
        self.assertEqual(sorted(p.name for p in (self.root / "third_party").iterdir()), [])

    def test_a_git_checkout_missing_pieces_is_kept(self):
        llama = self.root / "third_party" / "llama.cpp"
        (llama / ".git").mkdir(parents=True)
        (llama / "mine.txt").write_text("local work")
        with patch.object(S, "download") as dl, patch.object(S, "say"), self.assertRaises(SystemExit):
            S.get_llama_cpp()
        dl.assert_not_called()
        self.assertEqual((llama / "mine.txt").read_text(), "local work")


class Handler(BaseHTTPRequestHandler):
    """The stand-in servers: /404 refuses, /stall answers the HEAD then sends nothing, /slow moves a little at a time."""

    payload = bytes(range(256)) * 64   # (16 KiB, sent in 2 KiB pieces for /slow)

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.route(body=False)

    def do_GET(self):
        self.route(body=True)

    def route(self, body):
        self.server.hits.append((self.command, self.path))
        if self.path == "/404":
            self.send_response(404)
            self.send_header("Content-Length", "0")
        elif self.path == "/stall":
            self.send_response(200)
            self.send_header("Content-Length", "4096")
        elif self.path == "/slow":
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
        else:
            self.send_response(404)
        self.end_headers()
        if not body:
            return
        if self.path == "/stall":     # (the headers arrive, then silence: the connection is dead)
            deadline = time.time() + 10
            while not self.server.stop.is_set() and time.time() < deadline:
                time.sleep(0.05)
        elif self.path == "/slow":    # (slow but moving: must not be stopped)
            for i in range(0, len(self.payload), 2048):
                self.wfile.write(self.payload[i:i + 2048])
                self.wfile.flush()
                time.sleep(0.2)


class Stand(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.hits = []
        self.stop = threading.Event()


class FailsFast(unittest.TestCase):
    """A server's HTTP error (404) stops the download at once, naming the url and the entry; a connection that sends
    nothing is tried DL_STALL_TRIES times, then stops saying it stalled; a slow-but-moving transfer is never stopped."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.srv = Stand()
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.messages = []

        def boom(msg, hint=None, end=None):
            self.messages.append(msg)
            raise SystemExit(1)

        self.quiet = [patch.object(S, "fail", boom), patch.object(S, "ok"), patch.object(S, "warn"),
                      patch.object(S, "progress")]
        for q in self.quiet:
            q.start()

    def tearDown(self):
        self.srv.stop.set()
        self.srv.shutdown()
        self.srv.server_close()
        for q in self.quiet:
            q.stop()
        self.tmp.cleanup()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.srv.server_address[1]}"

    def test_a_refused_download_stops_at_once(self):
        dst = self.dir / "model.gguf"
        with self.assertRaises(SystemExit):
            S.download(self.base + "/404", dst, what="the model")
        self.assertEqual(len(self.messages), 1)
        for word in ("404", self.base + "/404", "the model"):
            self.assertIn(word, self.messages[0])
        self.assertEqual(self.srv.hits, [("HEAD", "/404")])   # (one ask: a dead address is not asked five times)

    def test_a_dead_connection_stops_after_three_tries(self):
        dst = self.dir / "model.gguf"
        with patch.multiple(S, DL_STALL_S=1, DL_RETRY_S=0), self.assertRaises(SystemExit):
            S.download(self.base + "/stall", dst, what="the model")
        self.assertEqual(len(self.messages), 1)
        for word in ("stalled", self.base + "/stall", "the model"):
            self.assertIn(word, self.messages[0])
        self.assertEqual(self.srv.hits, [("HEAD", "/stall")] + [("GET", "/stall")] * S.DL_STALL_TRIES)

    def test_a_slow_but_moving_download_finishes(self):
        dst = self.dir / "model.gguf"
        with patch.object(S, "DL_STALL_S", 2):
            S.download(self.base + "/slow", dst, what="the model")
        self.assertEqual(self.messages, [])
        self.assertEqual(dst.read_bytes(), Handler.payload)
        self.assertTrue(S.done(dst))


if __name__ == "__main__":
    unittest.main()