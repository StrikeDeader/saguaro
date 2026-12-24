"""main and the entry points: the argument handling, the --once / --plain output (CLI3) and the S10 dispatch:
the dashboard screen by default, the plain renderer for --once / --plain / --vt100 and without Textual.

No server is started and no port is opened: the fetch is stubbed to the real payload
(ref/metrics-mangonel.json + ref/health-mangonel.json), and the live checks run
`saguaro.py monitor` / `saguaro.py stats` / `saguaro.py --monitor` / `saguaro.py --stats` against a
closed port (127.0.0.1:1 - refused, exit 1), plus `saguaro.py top`, which is refused with a
one-line hint.

    python -m unittest tools.saguaro_top.test_main
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from tools.saguaro_top import fetch, keys, view
from tools.saguaro_top.main import parse_args, run
from tools.saguaro_top.render import Renderer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

TERM = mock.patch("shutil.get_terminal_size",
                  lambda fallback=(80, 24): os.terminal_size((80, 24)))


def payload():
    m = json.loads((HERE / "fixtures" / "metrics-mangonel.json").read_text())
    h = json.loads((HERE / "fixtures" / "health-mangonel.json").read_text())
    return m, h


def ok_fetch(m: dict, h: dict):
    def get_json(url, api_key=None, timeout=4.0):
        return h if url.endswith("/health") else m
    return get_json


def recording_fetch(seen: list):
    def get_json(url, api_key=None, timeout=4.0):
        seen.append((url, api_key))
        raise fetch.FetchError("stubbed down")
    return get_json


class Args(unittest.TestCase):
    def test_defaults(self):
        a = parse_args([])
        self.assertIsNone(a.url)
        self.assertIsNone(a.config)
        self.assertIsNone(a.port)                    # the config's port, else 8080
        self.assertEqual(a.host, "127.0.0.1")
        self.assertEqual(a.interval, 1.0)
        self.assertFalse(a.once)
        self.assertFalse(a.plain)
        self.assertFalse(a.vt100)

    def test_the_options_parse(self):
        a = parse_args(["--url", "http://h:9", "--key", "K", "--config", "c.json",
                        "--interval", "0.5", "--timeout", "2", "--colors", "16",
                        "--graph", "block", "--vt100", "--once", "--plain"])
        self.assertTrue(a.once and a.plain and a.vt100)
        self.assertEqual((a.url, a.key, a.colors, a.graph), ("http://h:9", "K", "16", "block"))

    def test_bad_choices_stop_at_the_parse(self):
        for bad in (["--colors", "cyan"], ["--graph", "dots"], ["--port", "x"]):
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()) as err:
                parse_args(bad)
            self.assertEqual(err.getvalue(), "")     # argparse's complaint went to stderr

    def test_config_gives_the_port_and_the_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "saguaro-test.json"
            p.write_text(json.dumps({"port": 43210, "api_key": ["k2", "k1"]}))
            seen: list = []
            with TERM, mock.patch.object(fetch, "get_json", recording_fetch(seen)), \
                    redirect_stdout(io.StringIO()):
                rc = run(parse_args(["--once", "--config", str(p),
                                     "--colors", "none", "--graph", "ascii"]))
        self.assertEqual(rc, 1)
        self.assertEqual(seen, [("http://127.0.0.1:43210/health", "k2")])

    def test_url_and_port_and_key_beat_the_config(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "saguaro-test.json"
            p.write_text(json.dumps({"port": 43210, "api_key": "k"}))
            seen: list = []
            with TERM, mock.patch.object(fetch, "get_json", recording_fetch(seen)), \
                    redirect_stdout(io.StringIO()):
                run(parse_args(["--once", "--config", str(p), "--port", "9999",
                                "--key", "Z", "--colors", "none", "--graph", "ascii"]))
            self.assertEqual(seen, [("http://127.0.0.1:9999/health", "Z")])
            seen.clear()
            with TERM, mock.patch.object(fetch, "get_json", recording_fetch(seen)), \
                    redirect_stdout(io.StringIO()):
                run(parse_args(["--once", "--config", str(p), "--url", "http://h:12",
                                "--colors", "none", "--graph", "ascii"]))
            self.assertEqual(seen, [("http://h:12/health", "k")])

    def test_a_missing_config_falls_back_quietly(self):
        seen: list = []
        with TERM, mock.patch.object(fetch, "get_json", recording_fetch(seen)), \
                redirect_stdout(io.StringIO()):
            run(parse_args(["--once", "--config", "no-such-run.json",
                            "--colors", "none", "--graph", "ascii"]))
        self.assertEqual(seen, [("http://127.0.0.1:8080/health", None)])


class Once(unittest.TestCase):
    def test_once_prints_exactly_the_built_frame(self):
        m, h = payload()
        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", ok_fetch(m, h)), redirect_stdout(out):
            rc = run(parse_args(["--once", "--colors", "none", "--graph", "ascii"]))
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(),
                         "\n".join(view.build(m, h, Renderer("none"), "ascii", 80, 24)) + "\n")

    def test_once_of_a_dead_engine_exits_1_on_the_disconnected_frame(self):
        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", recording_fetch([])), \
                redirect_stdout(out):
            rc = run(parse_args(["--once", "--colors", "none", "--graph", "ascii"]))
        self.assertEqual(rc, 1)
        self.assertIn("down", out.getvalue())
        self.assertNotIn("\x1b", out.getvalue())

    def test_plain_once_has_no_escape_codes_even_with_colours_asked(self):
        m, h = payload()
        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", ok_fetch(m, h)), redirect_stdout(out):
            rc = run(parse_args(["--once", "--plain", "--colors", "truecolor"]))
        self.assertEqual(rc, 0)
        self.assertNotIn("\x1b", out.getvalue())

    def test_a_colour_once_does_carry_escapes(self):
        m, h = payload()
        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", ok_fetch(m, h)), redirect_stdout(out):
            rc = run(parse_args(["--once", "--colors", "truecolor", "--graph", "braille"]))
        self.assertEqual(rc, 0)
        self.assertIn("\x1b[38;2;98;189;124m", out.getvalue())      # the accent green


class Plain(unittest.TestCase):
    def test_plain_prints_one_frame_per_interval_and_stops_cleanly(self):
        m, h = payload()
        real_sleep = time.sleep
        naps: list = []

        def fake_sleep(s):
            naps.append(s)
            if len(naps) >= 2:
                raise KeyboardInterrupt
            real_sleep(s)

        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", ok_fetch(m, h)), \
                mock.patch("time.sleep", fake_sleep), redirect_stdout(out):
            rc = run(parse_args(["--plain", "--interval", "0.2", "--graph", "ascii"]))
        self.assertEqual(rc, 0)
        self.assertEqual(len(naps), 2)
        text = out.getvalue()
        self.assertNotIn("\x1b", text)                        # no escape codes at all
        self.assertEqual(text, ("\n".join(view.build(m, h, Renderer("none"), "ascii", 80, 24))
                                + "\n") * 2)                  # two full frames, back to back
        self.assertEqual(text.count("saguaro-monitor Saguaro"), 2)


class Keys(unittest.TestCase):
    def test_the_cycles_and_toggles(self):
        st = {"color": "truecolor", "graph": "braille", "paused": False, "help": False}
        self.assertFalse(keys.apply_key(st, "c"))
        self.assertEqual(st["color"], "256")
        for _ in range(3):
            keys.apply_key(st, "c")
        self.assertEqual(st["color"], "truecolor")            # the cycle closes
        for _ in range(4):
            keys.apply_key(st, "g")
        self.assertEqual(st["graph"], "block")                # braille -> block -> ascii, again
        keys.apply_key(st, "p")
        self.assertTrue(st["paused"])
        keys.apply_key(st, "?")
        self.assertTrue(st["help"])
        self.assertFalse(keys.apply_key(st, "p"))
        self.assertFalse(st["paused"])
        self.assertTrue(keys.apply_key(st, "q"))              # q quits
        self.assertTrue(keys.apply_key(st, "Q"))

    def test_unknown_keys_change_nothing(self):
        st = {"color": "16", "graph": "ascii", "paused": True, "help": True}
        before = dict(st)
        for ch in ("x", " ", "\x1b", "[", "A", "\r"):
            self.assertFalse(keys.apply_key(st, ch))
        self.assertEqual(st, before)

    def test_a_non_terminal_keyboard_is_a_no_op(self):
        k = keys.Keys(io.StringIO("q"))
        k.start()
        self.assertIsNone(k.poll(0))
        k.stop()                                              # no termios, no exception


class Dashboard(unittest.TestCase):
    """S10: the default `monitor` opens the dashboard screen attached to the server; the plain renderer stays
    exactly for --once / --plain / --vt100, and is the fallback when Textual is missing (one line says so)."""

    def test_the_default_opens_the_dashboard_screen(self):
        made = []

        class Fake:
            def run(self):
                made.append("ran")
                return 0
        with mock.patch("tools.saguaro_top.main.dashboard_app",
                        lambda b, k, i, g=None: made.append((b, k, i, g)) or Fake()):
            self.assertEqual(run(parse_args(["--key", "K", "--port", "43210"])), 0)
        self.assertEqual(made[0], ("http://127.0.0.1:43210", "K", 1.0, None))
        self.assertEqual(made[1], "ran")

    def test_graph_pins_the_dashboard_screen_too(self):
        # T1: --graph reaches the dashboard screen too (b cycles its graphs live; ascii is left to the
        # screen's own detection - a terminal that needs ascii has no block characters either)
        made = []

        class Fake:
            def run(self):
                return 0
        with mock.patch("tools.saguaro_top.main.dashboard_app",
                        lambda b, k, i, g=None: made.append(g) or Fake()):
            self.assertEqual(run(parse_args(["--graph", "block"])), 0)
        self.assertEqual(made, ["block"])

    def test_the_plain_flags_never_touch_the_dashboard(self):
        boom = lambda *a: (_ for _ in ()).throw(AssertionError("the dashboard must not open"))  # noqa: E731
        with mock.patch("tools.saguaro_top.main.dashboard_app", side_effect=boom), \
                TERM, mock.patch.object(fetch, "get_json", recording_fetch([])), redirect_stdout(io.StringIO()):
            self.assertEqual(run(parse_args(["--once", "--colors", "none", "--graph", "ascii"])), 1)
            self.assertEqual(run(parse_args(["--once", "--vt100"])), 1)     # --vt100: no Textual, plain frame
        with mock.patch("tools.saguaro_top.main.dashboard_app", side_effect=boom), \
                TERM, mock.patch.object(fetch, "get_json", ok_fetch(*payload())), \
                mock.patch("time.sleep", lambda s: (_ for _ in ()).throw(KeyboardInterrupt())), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run(parse_args(["--plain", "--interval", "5"])), 0)

    def test_plain_frames_are_unchanged_on_the_way_in(self):
        # --once keeps printing exactly view.build's frame (the plain output did not move into the dispatch)
        m, h = payload()
        out = io.StringIO()
        with TERM, mock.patch.object(fetch, "get_json", ok_fetch(m, h)), redirect_stdout(out):
            rc = run(parse_args(["--once", "--colors", "none", "--graph", "ascii"]))
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(),
                         "\n".join(view.build(m, h, Renderer("none"), "ascii", 80, 24)) + "\n")

    def test_without_textual_one_line_says_so_and_the_plain_loop_runs(self):
        with mock.patch("tools.saguaro_top.main.dashboard_app", side_effect=ImportError("no textual")), \
                mock.patch("tools.saguaro_top.main.plain_run", return_value=7) as plain, \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(run(parse_args(["--url", "http://h:9"])), 7)
        plain.assert_called_once()
        said = out.getvalue().splitlines()
        self.assertEqual(len(said), 1)                        # the note is one line
        self.assertIn("Textual", said[0])
        self.assertIn("plain", said[0])


class EntryPoints(unittest.TestCase):
    """The real `saguaro.py` route (a subprocess, as a user runs it) against a closed port."""

    def run_saguaro(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "saguaro.py", *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)

    def test_saguaro_py_monitor_positional(self):
        p = self.run_saguaro("monitor", "--once", "--url", "http://127.0.0.1:1",
                             "--colors", "none", "--graph", "ascii")
        self.assertEqual(p.returncode, 1)                     # --once: 1 when the fetch failed
        self.assertIn("down", p.stdout)
        self.assertNotIn("\x1b", p.stdout)

    def test_saguaro_py_stats_alias_positional(self):
        p = self.run_saguaro("stats", "--once", "--url", "http://127.0.0.1:1",
                             "--colors", "none", "--graph", "ascii")
        self.assertEqual(p.returncode, 1)
        self.assertIn("down", p.stdout)
        self.assertNotIn("\x1b", p.stdout)

    def test_saguaro_py_double_dash_monitor_anywhere(self):
        p = self.run_saguaro("--once", "--monitor", "--plain", "--url", "http://127.0.0.1:1")
        self.assertEqual(p.returncode, 1)
        self.assertIn("down", p.stdout)
        self.assertNotIn("\x1b", p.stdout)

    def test_saguaro_py_double_dash_stats_anywhere(self):
        p = self.run_saguaro("--once", "--stats", "--plain", "--url", "http://127.0.0.1:1")
        self.assertEqual(p.returncode, 1)
        self.assertIn("down", p.stdout)

    def test_top_is_refused_with_a_one_line_hint(self):
        for words in (["top"], ["top", "--once"], ["--top", "--once"]):
            p = self.run_saguaro(*words, "--url", "http://127.0.0.1:1")
            self.assertEqual(p.returncode, 2)
            self.assertEqual(p.stdout, "")                    # nothing runs: not even one frame
            lines = p.stderr.strip().splitlines()
            self.assertEqual(len(lines), 1)                   # the hint is one line
            self.assertIn("top", lines[0])
            self.assertIn("monitor", lines[0])

    def test_monitor_help_lists_its_options(self):
        p = self.run_saguaro("monitor", "--help")
        self.assertEqual(p.returncode, 0)
        for want in ("--once", "--plain", "--config", "--key", "--vt100", "llama-swap"):
            self.assertIn(want, p.stdout)

    def test_the_main_help_mentions_monitor(self):
        p = self.run_saguaro("--help")
        self.assertEqual(p.returncode, 0)
        self.assertIn("./saguaro.sh monitor", p.stdout)


if __name__ == "__main__":
    unittest.main()
