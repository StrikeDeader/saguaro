"""serve/test_settings_refusal.py - a config whose "settings" block sets who can connect where nothing reads it does not
start a server (tools/settings_schema.py's connection_refusal), whatever the engine, and before anything listens or
loads; a switch or restart from the page into such a config is refused with the server still up.  The engine is a script
that only writes a marker: no GPU, no model.

    python -m unittest serve.test_settings_refusal
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import card_hold as CH  # noqa: E402
import settings_schema as SS  # noqa: E402
from serve import admin, driver, models, server  # noqa: E402

SECRET = "sk-do-not-show-7f3a"
ENGINES = {"GLM": {"exe": "saguaro-glm"}, "DeepSeek": {"exe": "saguaro-ds4"}, "MiniMax": {"exe": "saguaro-mm3"},
           "Hy4": {"exe": "saguaro-hy4"}, "Inkling": {"exe": "saguaro-ik2"}, "Ling": {"exe": "saguaro-ling"},
           "Qwen3.8": {"exe": "saguaro-qfn"}, "Qwen4": {"exe": "saguaro-qfn", "arch": "qwen4exp"},
           "model host": {"exe": "saguaro-model", "engine": "model-host", "family": "glimmer", "pack": "none.gguf"}}


class Folder(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="settings-refusal-"))
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.marker, self.log = self.d / "engine-ran", self.d / "engine.log"

    def config(self, name="saguaro-test.json", exe="saguaro-glm", **more) -> Path:
        eng = self.d / exe
        eng.write_text(f"#!{sys.executable}\nopen({str(self.marker)!r}, 'w').write('ran')\n")
        eng.chmod(0o755)
        p = self.d / name
        p.write_text(json.dumps({"exe": str(eng), "args": [], "model_name": "test", "log": str(self.log),
                                 "tokenizer": str(self.d / "no-tokenizer"), **more}))
        return p


class Starts(Folder):
    def start(self, cfg: Path, *flags, **env):
        e = {k: v for k, v in os.environ.items() if k not in ("SAGUARO_API_KEY", "SAGUARO_ALLOW", CH.TOKEN_ENV)}
        e.update({CH.DIR_ENV: str(self.d / "hold.d"), "SAGUARO_NOTES_DIR": str(self.d), **env})
        return subprocess.run([sys.executable, "-m", "serve.server", "--config", str(cfg), "--port", "0", *flags],
                              cwd=str(ROOT), env=e, capture_output=True, text=True, timeout=120)

    def test_every_engine_refuses_before_it_listens_or_loads(self):
        for name, eng in ENGINES.items():
            with self.subTest(engine=name):
                self.log.unlink(missing_ok=True)
                r = self.start(self.config(**eng, settings={"api_key": SECRET}))
                out = r.stdout + r.stderr
                self.assertEqual(r.returncode, SS.EX_CONFIG, out)
                self.assertIn('[saguaro] does not start: the config\'s "settings" block sets who can connect', r.stderr)
                self.assertIn('"api_key" (the server would run without an API key; set it with --api-key', r.stderr)
                self.assertEqual(r.stderr.count("does not start"), 1)
                self.assertIn("does not start", self.log.read_text())
                self.assertNotIn(SECRET, out + self.log.read_text())
                self.assertFalse(self.marker.exists())
                self.assertNotIn("tokenizer", out)              # (the check that comes right after the port is bound)

    def test_a_flag_with_the_same_key_starts_and_the_key_is_named_once(self):
        r = self.start(self.config(settings={"api_key": SECRET}), "--api-key", SECRET)
        self.assertIn("tokenizer is missing", r.stderr)         # (past the refusal: the test's config has none)
        self.assertEqual(r.stdout.count("without effect"), 1)
        self.assertIn("api_key (set it with", r.stdout)
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        r = self.start(self.config(settings={"api_key": SECRET}), SAGUARO_API_KEY=SECRET)
        self.assertIn("tokenizer is missing", r.stderr)
        r = self.start(self.config(settings={"api_key": SECRET}), "--api-key", "another")
        self.assertEqual(r.returncode, SS.EX_CONFIG)

    def test_other_keys_warn_on_one_line_and_start(self):
        for name, eng in (("GLM", ENGINES["GLM"]), ("Qwen4", ENGINES["Qwen4"])):
            with self.subTest(engine=name):
                r = self.start(self.config(**eng, settings={"max_context": 81234, "memory_mode": "dedicated"},
                                           env={"SAGUARO_HC_P40": "7731"}))
                self.assertIn("tokenizer is missing", r.stderr)
                lines = [ln for ln in r.stdout.splitlines() if "without effect" in ln]
                self.assertEqual(len(lines), 2, r.stdout)
                self.assertIn("max_context (set it with --context)", lines[0])
                (self.assertIn if name == "GLM" else self.assertNotIn)("memory_mode", lines[0])
                self.assertIn("SAGUARO_HC_P40", lines[1])
                self.assertNotIn("81234", r.stdout + r.stderr)
                self.assertNotIn("7731", r.stdout + r.stderr)

    def test_a_config_without_the_block_has_no_new_line(self):
        r = self.start(self.config(api_key="k", host="127.0.0.1", rank_ceiling=5))
        self.assertIn("tokenizer is missing", r.stderr)
        for words in ("without effect", "does not start", "old setting form", '"settings"'):
            self.assertNotIn(words, r.stdout + r.stderr)


class Switches(Folder):
    """The running server: every way it would end into a start says no first, and stays."""

    def setUp(self):
        super().setUp()
        self.run = self.config("saguaro-run.json")
        self.bad = self.config("saguaro-bad.json", settings={"api_key": SECRET})
        self.svc = SimpleNamespace(
            config_path=str(self.run), models_root=lambda: self.d, _model_path=lambda n: self.d / n,
            _is_running=lambda p: p == self.run, _restart_busy=lambda: None, card_hold_cfg=None, fifo=threading.Lock(),
            start_flags={"host": None, "api_key": "", "allow": ""}, listen=("127.0.0.1", 1), model_restart=None,
            closed=[], close_for_restart=lambda *a: self.svc.closed.append(1))
        self.svc._restart_into = lambda p, why: driver._restart_into(self.svc, p, why)
        self.svc._restart_for_models = lambda n, why: driver._restart_for_models(self.svc, n, why)
        self.enterContext(mock.patch.dict(os.environ, {"SAGUARO_RESTART_ON_UPDATE": "1"}))
        self.enterContext(mock.patch.object(models, "missing", return_value=None))
        self.note = self.d / models.SWITCH_FILE

    def refused(self, call) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(ValueError) as cm:
            call()
        said = str(cm.exception)
        self.assertIn("api_key", said)
        self.assertNotIn(SECRET, said + out.getvalue())
        self.assertFalse(self.note.exists())
        self.assertEqual(self.svc.closed, [])
        return said

    def test_a_switch(self):
        before = self.bad.read_text()
        self.assertIn("saguaro-bad.json cannot start: ", self.refused(lambda: admin.switch_model(self.svc, "saguaro-bad.json")))
        self.assertEqual(self.bad.read_text(), before)
        with mock.patch.dict(os.environ, {"SAGUARO_RESTART_ON_UPDATE": ""}):      # (only "start this one next")
            self.refused(lambda: admin.switch_model(self.svc, "saguaro-bad.json"))
        self.refused(lambda: driver._restart_into(self.svc, self.bad, "switch"))

    def test_a_switch_whose_start_gets_the_same_key_as_a_flag_goes_on(self):
        self.svc.start_flags["api_key"] = SECRET
        with mock.patch.object(driver.threading, "Thread"), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(admin.switch_model(self.svc, "saguaro-bad.json")["restarts"])
        self.assertTrue(self.note.exists())

    def test_a_config_edited_while_the_switch_waited(self):
        self.note.write_text("{}")
        self.svc.model_restart = {"to": "saguaro-bad.json"}
        with mock.patch.object(driver.time, "sleep"), mock.patch.object(driver.os, "_exit") as end, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            driver._restart_for_models(self.svc, "saguaro-bad.json", "switch")
        end.assert_not_called()
        self.assertIn("the switch to saguaro-bad.json is cancelled", out.getvalue())
        self.assertNotIn(SECRET, out.getvalue())
        self.assertIsNone(self.svc.model_restart)
        self.assertFalse(self.note.exists())

    def test_this_servers_own_restarts(self):
        self.svc.config_path = str(self.bad)
        self.svc._is_running = lambda p: p == self.bad
        before = self.bad.read_text()
        self.refused(lambda: admin.set_port(self.svc, 18999))
        self.refused(lambda: admin.model_settings(self.svc, "saguaro-bad.json", {"gpus": [0]}))
        with mock.patch.object(admin.time, "sleep"), mock.patch.object(admin.os, "_exit") as end, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            admin._restart_on_port(self.svc, 18999)
        end.assert_not_called()
        self.assertIn("the move to port 18999 is cancelled", out.getvalue())
        self.assertEqual(self.bad.read_text(), before)

    def test_an_update_from_the_page(self):
        from serve.update import Updater
        up = Updater("1.0.0")
        self.svc.config_path = str(self.bad)
        with mock.patch.object(up, "newer", return_value=True), mock.patch.object(up, "blocker", return_value=None):
            self.refused(lambda: up.start(self.svc))
        self.assertFalse(up.busy())

    def test_the_failed_pages_buttons(self):
        state = server.LoadState("test", config_path=str(self.bad))
        with mock.patch.object(server, "_restart_after_answer"), \
                mock.patch.dict(os.environ, {"SAGUARO_NOTES_DIR": str(self.d)}):
            self.refused(lambda: server.start_again(state))
            state.config_path = str(self.run)
            with mock.patch.object(server, "read_last_good", return_value={"config": self.bad.name, "path": str(self.bad)}):
                self.refused(lambda: server.start_last_good(state))

    def test_the_page_gets_the_reason(self):
        """The running server's own answer over HTTP: a 400 with the text, and it goes on answering."""
        from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, serve
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ["</think>\n\nok"]), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.config_path = str(self.run)
        httpd = serve(svc, "127.0.0.1", 0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        req = urllib.request.Request(url + "/api/models/switch", json.dumps({"file": "saguaro-bad.json"}).encode(),
                                     {"Content-Type": "application/json"})
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=30)
        body = cm.exception.read().decode()
        self.assertEqual(cm.exception.code, 400, body)
        self.assertIn("cannot start", body)
        self.assertNotIn(SECRET, body)
        self.assertEqual(urllib.request.urlopen(url + "/health", timeout=30).status, 200)


if __name__ == "__main__":
    unittest.main()
