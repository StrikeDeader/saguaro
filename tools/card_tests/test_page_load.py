#!/usr/bin/env python3
"""tools/card_tests/test_page_load.py - page_load's verdicts on recorded logs and its argument handling - CPU
only, no server and no browser for everything but the last test (W1).

What is pinned here:

  RecordedLogs   - the PASS/FAIL decision on RECORDED console and network logs: tools/card_tests/testdata/
                   page_load/<scenario>/ carries a chromium stderr log (real chromium 156 lines), a network
                   log (the JSON list the playwright collector would hand decide(), with what a CLI asset
                   probe records), the dumped DOM (real chromium dumps of the mock-engine page and of the
                   idle loading screen, one of them with the composer stripped out) and expect.txt (the
                   verdict plus a phrase the reason must carry). The six scenarios: the clean booted page,
                   the 1.2.2 first-paint throw, the page's own files 404/aborted, the idle no-model page
                   with its 503s (a PASS - the 503s are the API's, not a broken page), a shell that drew
                   without its chat box, and the bare index.html whose module never ran.

  VerdictLine    - one line out, with the [chromium]/[playwright] tag, the problem note, the trailing-SLASH
                   base trimmed, and the SKIP line with exit 0 when no browser exists.

  KeyFile        - the key is read from the file, checked, noted and NEVER printed; an unreadable key file is
                   a FAIL that says so, an empty one only notes itself.

  BrowserChoice  - playwright wins when importable, the CLI chromium otherwise, the fallback when playwright
                   cannot launch, SKIP (exit 0) when nothing can load a page.

  CheckPage      - the REAL check_page over stubbed loaders - both branches hand the loader's verdict back
                   as the (ok, reason, problem) triple main() prints (the playwright branch once threw the
                   load's fourth value away and died with an UnboundLocalError on every box where the page
                   loaded), a raising playwright is the fallback signal, and main() over the real check_page
                   prints its one line.

  PlaywrightBrowserLeak - load_playwright over a stubbed playwright.sync_api: a launch that succeeded but a
                   new_page that throws still CLOSES the browser (the try/finally once started after the
                   launch, leaking the process), a failing launch closes nothing, and a clean load returns
                   the (dom, [], [], "") tuple.

  PlaywrightErrorDedup - one uncaught throw reaches playwright twice (the pageerror event AND chromium's
                   console "Uncaught ..." line): the load counts it once, the way the network's copy of a
                   dead request is already dropped - while a real console.error() still counts.

  Panels         - the three panels against what serve/web's views really draw (the real ChatPage and the real
                   Sidebar render under Node and the check's own missing_panels finds them; a renamed root
                   class or link must trip here, not turn the smoke green over a page it no longer reads), the
                   near-miss class names that are not the panels, and the clean_shell recording drawing them.

  StaticFiles    - which failed requests the line counts (the page's own files) and which it leaves to the
                   other smoke checks (health, metrics, v1/*, api/*, ...), and how a request is named.

  RealStaticPage - the check against serve/'s static page served from a throwaway http.server on localhost:
                   with no API behind it the app stands on its loading screen - the idle state - and the run
                    must PASS with exit 0. Runs only when this PC has a chromium (and that chromium can reach
                    a local server: a sandboxed browser that cannot skips, it is not a page break - and so
                    does one whose preflight probe hangs instead of answering).

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_page_load.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
import page_check as PC        # noqa: E402
import page_load as PL         # noqa: E402

DATA = Path(__file__).resolve().parent / "testdata" / "page_load"


def recorded(directory: Path):
    """one recorded scenario as the collectors hand it to decide(): (console errors, network events, dom)."""
    log = (directory / "console.log").read_text(encoding="utf-8")
    errors = [m for m in PC.console_errors(log) if not PL.FAILED_RES.search(m)]   # the load_chromium split
    failed = json.loads((directory / "network.json").read_text(encoding="utf-8"))
    dom = (directory / "dom.html").read_text(encoding="utf-8")
    want = (directory / "expect.txt").read_text(encoding="utf-8").splitlines()
    return errors, failed, dom, want[0], (want[1] if len(want) > 1 else "")


class RecordedLogs(unittest.TestCase):
    """decide() on the recordings: the six verdicts the release line has to get right."""

    def test_scenarios_present(self):
        names = sorted(p.name for p in DATA.iterdir() if (p / "expect.txt").exists())
        self.assertEqual(names, ["clean_shell", "console_error", "idle_no_model", "nothing_drawn",
                                 "shell_without_chat_box", "static_404"])

    def test_decisions(self):
        for directory in sorted(p for p in DATA.iterdir() if p.is_dir()):
            with self.subTest(scenario=directory.name):
                errors, failed, dom, want, phrase = recorded(directory)
                ok, reason = PL.decide(errors, failed, dom)
                self.assertEqual(ok, want == "PASS", reason)
                if phrase:
                    self.assertIn(phrase, reason)

    def test_console_errors_precede_what_drew(self):
        # the 1.2.2 lesson: the throw fails the page whatever state it left on screen
        for dom in ("", '<div class="start"></div>', '<div class="shell"></div>'):
            ok, reason = PL.decide(["Uncaught ReferenceError: startingView is not defined"], [], dom)
            self.assertFalse(ok)
            self.assertIn("console error", reason)
            self.assertIn("startingView", reason)


class VerdictLine(unittest.TestCase):
    """one line out: PASS/FAIL/SKIP, the browser tag, the problem note."""

    @staticmethod
    def _main(argv, browser=("chromium", "/usr/bin/chromium"), check=(True, "stub reason", "")):
        out = io.StringIO()
        with mock.patch.object(PL, "pick_browser", return_value=browser), \
             mock.patch.object(PL, "check_page", return_value=check), \
             contextlib.redirect_stdout(out):
            rc = PL.main(argv)
        return rc, out.getvalue()

    def test_pass_and_fail_lines(self):
        rc, line = self._main(["http://127.0.0.1:8095"])
        self.assertEqual((rc, line), (0, "PASS http://127.0.0.1:8095: [chromium] stub reason\n"))
        rc, line = self._main(["http://127.0.0.1:8095/"],                 # the shown base trims its trailing /
                              check=(False, "2 console error(s), first: boom", ""))
        self.assertEqual((rc, line), (1, "FAIL http://127.0.0.1:8095: [chromium] 2 console error(s), first: boom\n"))

    def test_problem_appended_as_note(self):
        rc, line = self._main(["http://h:1"], check=(False, "neither drew", "chromium exited 1"))
        self.assertEqual(rc, 1)
        self.assertIn("neither drew (chromium exited 1)", line)

    def test_skip_without_browser_exits_zero(self):
        rc, line = self._main(["http://h:1"], browser=(None, "neither playwright nor a chromium on this PC"))
        self.assertEqual(rc, 0)
        self.assertTrue(line.startswith("SKIP http://h:1: no browser on this PC"), line)
        self.assertIn("the page was not loaded", line)


class KeyFile(unittest.TestCase):
    """--key-file: checked and noted, never printed."""

    SECRET = "sk-SAGUARO-SECRET-9f3a1c"

    def _key_run(self, key_text, key_check, check=(True, "stub reason", "")):
        out = io.StringIO()
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(key_text)
            path = f.name
        try:
            with mock.patch.object(PL, "pick_browser", return_value=("chromium", "/usr/bin/chromium")), \
                 mock.patch.object(PL.PC, "key_check", key_check), \
                 mock.patch.object(PL, "check_page", return_value=check), \
                 contextlib.redirect_stdout(out):
                rc = PL.main(["http://127.0.0.1:8095", "--key-file", path])
        finally:
            os.unlink(path)
        return rc, out.getvalue()

    def test_refused_key_fails_without_printing_it(self):
        rc, line = self._key_run(self.SECRET + "\n",
                                 lambda base, key: (False, "the key file's key was refused (HTTP 401)"))
        self.assertEqual(rc, 1)
        self.assertIn("refused (HTTP 401)", line)
        self.assertNotIn(self.SECRET, line)

    def test_ok_key_notes_the_pass_line(self):
        rc, line = self._key_run(self.SECRET, lambda base, key: (True, "API key OK (200)"))
        self.assertEqual(rc, 0)
        self.assertTrue(line.endswith("(API key OK (200))\n"), line)
        self.assertNotIn(self.SECRET, line)

    def test_empty_key_file_only_notes(self):
        called = []
        rc, line = self._key_run("  \n", lambda *a: called.append(a) or (True, "unused"),
                                 check=(False, "the shell drew without: chat box", ""))
        self.assertEqual(called, [])                                  # nothing to check against /v1/models
        self.assertEqual(rc, 1)
        self.assertIn("the key file is empty, the key was not checked", line)

    def test_missing_key_file_fails(self):
        out = io.StringIO()
        with mock.patch.object(PL, "pick_browser", return_value=("chromium", "/usr/bin/chromium")), \
             contextlib.redirect_stdout(out):
            rc = PL.main(["http://h:1", "--key-file", str(Path(tempfile.gettempdir()) / "no-such-key-9f3a1c.txt")])
        self.assertEqual(rc, 1)
        self.assertIn("cannot be read", out.getvalue())


class BrowserChoice(unittest.TestCase):
    """playwright first when importable, the CLI chromium else, the fallback, the SKIP."""

    def test_playwright_wins_when_importable(self):
        with mock.patch.object(PL, "have_playwright", return_value=True):
            self.assertEqual(PL.pick_browser(), ("playwright", None))

    def test_cli_chromium_when_playwright_is_not_there(self):
        with mock.patch.object(PL, "have_playwright", return_value=False), \
             mock.patch.object(PL.PC, "find_browser", return_value="/usr/bin/chromium"):
            self.assertEqual(PL.pick_browser(), ("chromium", "/usr/bin/chromium"))

    def test_nothing_there_is_the_skip_reason(self):
        with mock.patch.object(PL, "have_playwright", return_value=False), \
             mock.patch.object(PL.PC, "find_browser", return_value=None):
            how, handle = PL.pick_browser()
            self.assertIsNone(how)
            self.assertIn("neither playwright", handle)

    def test_playwright_that_cannot_launch_falls_back_to_chromium(self):
        calls = [(None, "playwright could not load the page (no browser installed)", ""),
                 (True, "idle state: the loading screen drew (no model loaded yet)", "")]
        out = io.StringIO()
        with mock.patch.object(PL, "pick_browser", return_value=("playwright", None)), \
             mock.patch.object(PL, "check_page", side_effect=calls), \
             mock.patch.object(PL.PC, "find_browser", return_value="/usr/bin/chromium"), \
             contextlib.redirect_stdout(out):
            rc = PL.main(["http://h:1"])
        self.assertEqual(rc, 0)
        self.assertIn("[chromium] idle state", out.getvalue())

    def test_playwright_that_cannot_launch_and_no_chromium_skips(self):
        out = io.StringIO()
        with mock.patch.object(PL, "pick_browser", return_value=("playwright", None)), \
             mock.patch.object(PL, "check_page", return_value=(None, "playwright could not load the page (x)", "")), \
             mock.patch.object(PL.PC, "find_browser", return_value=None), \
             contextlib.redirect_stdout(out):
            rc = PL.main(["http://h:1"])
        self.assertEqual(rc, 0)
        self.assertTrue(out.getvalue().startswith("SKIP"), out.getvalue())
        self.assertIn("no chromium", out.getvalue())

    def test_the_browsers_are_the_ones_page_check_knows(self):
        # one shared browser list for both page tools: chromium, chromium-browser, google-chrome
        self.assertEqual(PC.BROWSERS, ("chromium", "chromium-browser", "google-chrome"))


@contextlib.contextmanager
def stub_playwright(browser=None, launch_error=None):
    """install a fake playwright.sync_api whose chromium.launch() hands back `browser` (or throws) -
    this box has no playwright, so load_playwright is otherwise never runnable in a test."""
    pw = mock.MagicMock()
    pw.__enter__.return_value = pw
    if launch_error is not None:
        pw.chromium.launch.side_effect = launch_error
    else:
        pw.chromium.launch.return_value = browser
    mod = types.ModuleType("playwright.sync_api")
    mod.sync_playwright = mock.Mock(return_value=pw)
    pkg = types.ModuleType("playwright")
    pkg.sync_api = mod
    names = ("playwright", "playwright.sync_api")
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update({names[0]: pkg, names[1]: mod})
    try:
        yield
    finally:
        for n, old in saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


class PlaywrightBrowserLeak(unittest.TestCase):
    """load_playwright over a stubbed playwright.sync_api (this box has no playwright, so the real one is
    never importable here): a launch() that succeeded but a new_page() that throws must still close the
    launched browser - the try/finally used to start after the launch (REVIEW-RESULT finding 2), and the
    exception still reaches check_page's fallback catch."""

    def test_a_throwing_new_page_still_closes_the_browser(self):
        browser = mock.MagicMock()
        browser.new_page.side_effect = RuntimeError("new_page exploded")
        with stub_playwright(browser), self.assertRaises(RuntimeError):
            PL.load_playwright("http://h:1", 1)
        browser.close.assert_called_once()

    def test_a_failing_launch_has_nothing_to_close(self):
        browser = mock.MagicMock()
        with stub_playwright(launch_error=RuntimeError("no browser installed")), \
             self.assertRaises(RuntimeError):
            PL.load_playwright("http://h:1", 1)
        browser.close.assert_not_called()

    def test_launch_success_returns_the_clean_load(self):
        browser = mock.MagicMock()
        browser.new_page.return_value.content.return_value = '<div class="start"></div>'
        with stub_playwright(browser):
            dom, errors, failed, problem = PL.load_playwright("http://h:1", 1)
        self.assertEqual((dom, errors, failed, problem), ('<div class="start"></div>', [], [], ""))
        browser.close.assert_called_once()


class PlaywrightErrorDedup(unittest.TestCase):
    """one uncaught throw reaches playwright TWICE - the pageerror event and chromium's console
    "Uncaught ..." line - and the one line must count it once, the way the FAILED_RES filter already
    counts a dead request once (REVIEW-RESULT finding 2): the console listener drops the console copies
    of throws (pageerror owns them) and of failed resources, while real console.error()s still count."""

    def _load_firing(self, events):
        """load_playwright over the stub, firing (event, arg) pairs while the page "navigates"."""
        browser = mock.MagicMock()
        page = browser.new_page.return_value
        page.content.return_value = '<div class="shell"></div>'

        def fire(*_a, **_k):
            handlers = {call.args[0]: call.args[1] for call in page.on.call_args_list}
            for name, arg in events:
                handlers[name](arg)

        page.goto.side_effect = fire
        with stub_playwright(browser):
            return PL.load_playwright("http://h:1", 1)

    @staticmethod
    def _msg(text, type_="error"):
        return types.SimpleNamespace(type=type_, text=text)

    def test_one_throw_is_one_console_error(self):
        # the same Uncaught TypeError seen as a pageerror AND as chromium's console line: counted once
        dom, errors, failed, problem = self._load_firing([
            ("pageerror", "TypeError: Cannot read properties of undefined (reading 'x')"),
            ("console", self._msg("Uncaught TypeError: Cannot read properties of undefined (reading 'x')")),
        ])
        self.assertEqual(errors, ["TypeError: Cannot read properties of undefined (reading 'x')"])

    def test_real_console_errors_still_count(self):
        # a console.error() the app itself logs is no one else's copy - it stays, and in order;
        # the "Failed to load resource" copy of a dead request stays dropped (the network owns it)
        dom, errors, failed, problem = self._load_firing([
            ("pageerror", "TypeError: boom"),
            ("console", self._msg("Uncaught TypeError: boom")),
            ("console", self._msg("the app logged its own problem")),
            ("console", self._msg("Failed to load resource: the server responded with a status of 404")),
            ("console", self._msg("a word of warning", "warning")),
        ])
        self.assertEqual(errors, ["TypeError: boom", "the app logged its own problem"])


class CheckPage(unittest.TestCase):
    """the REAL check_page over stubbed loaders: both branches must hand the loader's verdict back as the
    (ok, reason, problem) triple main() prints - the playwright branch once threw the load's fourth value
    away (into _) and raised UnboundLocalError on every box where the page loaded (REVIEW-RESULT finding 1,
    hidden until then by every test mocking check_page wholesale)."""

    @staticmethod
    def _clean():
        return (DATA / "clean_shell" / "dom.html").read_text(encoding="utf-8")

    def test_playwright_success_returns_the_loaders_verdict(self):
        with mock.patch.object(PL, "load_playwright", return_value=(self._clean(), [], [], "")):
            ok, reason, problem = PL.check_page("http://h:1", "playwright", None)
        self.assertTrue(ok, reason)
        self.assertIn("chat box, model line and Models link drew", reason)
        self.assertEqual(problem, "")                     # load_playwright's own clean-run note

    def test_playwright_console_error_fails_the_page(self):
        with mock.patch.object(PL, "load_playwright",
                               return_value=(self._clean(), ["Uncaught TypeError: x"], [], "")):
            ok, reason, problem = PL.check_page("http://h:1", "playwright", None)
        self.assertFalse(ok)
        self.assertIn("1 console error(s), first: Uncaught TypeError: x", reason)
        self.assertEqual(problem, "")

    def test_chromium_branch_carries_the_problem_note(self):
        with mock.patch.object(PL, "load_chromium", return_value=("", [], [], "chromium exited 1")):
            ok, reason, problem = PL.check_page("http://h:1", "chromium", "/usr/bin/chromium")
        self.assertFalse(ok)
        self.assertIn("neither the app shell nor the loading screen drew", reason)
        self.assertEqual(problem, "chromium exited 1")

    def test_playwright_that_raises_is_the_fallback_signal(self):
        with mock.patch.object(PL, "load_playwright", side_effect=Exception("no browser installed")):
            ok, reason, problem = PL.check_page("http://h:1", "playwright", None)
        self.assertIsNone(ok)                             # main()'s cue for the CLI chromium / the SKIP
        self.assertIn("playwright could not load the page (no browser installed)", reason)
        self.assertEqual(problem, "")

    def test_main_over_the_real_check_page_prints_its_one_line(self):
        # the whole pipeline this module never ran before: only the loader stubbed, check_page real
        out = io.StringIO()
        with mock.patch.object(PL, "pick_browser", return_value=("playwright", None)), \
             mock.patch.object(PL, "load_playwright", return_value=(self._clean(), [], [], "")), \
             contextlib.redirect_stdout(out):
            rc = PL.main(["http://h:1"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(),
                         "PASS http://h:1: [playwright] chat box, model line and Models link drew\n")


# the Node harness for the Panels test: the stubs the app's modules need off a browser (the same shape as
# tools/test_page_check.py's NODE_PAGE_STUBS), and the body that renders the real ChatPage (an empty chat: the
# greeting's ModelCard and its centred Composer) and the real Sidebar under the real preact.  The markup comes
# back as one JSON line; process.exit beats the post-commit effect timers, which belong to the live page (the
# chromium tests below), not to the first paint this test reads.
PANEL_STUBS = """
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
Object.defineProperty(globalThis, "navigator", {value: {platform: "linux", userAgent: "node"}, configurable: true, writable: true});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.document = {documentElement: el, body: el, head: el, hidden: true, activeElement: null,
                       addEventListener: noop, removeEventListener: noop, querySelector: () => null,
                       createElement: () => el, getElementById: () => el, createElementNS: (ns, t) => el,
                       createTextNode: (s) => ({nodeType: 3, nodeValue: s, data: s}), contains: () => false};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
globalThis.history = {replaceState: noop};
const web = process.argv[2];
const {html, render} = await import(web + "/preact.js");
const st = await import(web + "/state.js");
const cv = await import(web + "/chat-view.js");
const sb = await import(web + "/sidebar.js");
"""

PANEL_BODY = """
const esc = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
const renderAll = (v) => { if (v == null || typeof v === "boolean") return "";
  if (Array.isArray(v)) return v.map(renderAll).join("");
  if (typeof v !== "object") return esc(v);
  if (typeof v.type === "function") return renderAll(v.type(v.props));
  const at = Object.entries(v.props).filter(([k, x]) => k !== "children" && !k.startsWith("on") && x != null && x !== false)
    .map(([k, x]) => ` ${k}="${esc(x)}"`).join("");
  return `<${v.type}${at}>${renderAll(v.props.children)}</${v.type}>`; };
st.S.current = {id: 1, title: "", messages: [], system: "", thinking: null, thinkingFor: null};
const out = {};
const cap = () => {
  out.chat = renderAll(cv.ChatPage());     // (an empty chat: the greeting's ModelCard and its centred Composer)
  out.side = renderAll(sb.Sidebar({}));
  return null;
};
render(html`<${cap}/>`, el);
const {writeSync} = await import("node:fs");
writeSync(1, JSON.stringify(out) + "\\n");
process.exit(0);
"""


class Panels(unittest.TestCase):
    """the three panels against what serve/web's views really draw."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_the_app_really_draws_the_three_panels(self):
        # (was a pin over chat-view.js's and sidebar.js's text - the three panel markers; P1 item 7: it runs -
        #  the real ChatPage and the real Sidebar render under Node over the real preact, and the page-load
        #  check's own missing_panels finds all three panels in what the app draws: the chat box (#composer-
        #  input, the greeting's centred Composer), the model line (the greeting's ModelCard) and the Models
        #  link (the sidebar's nav-item).  A renamed root class or link must trip here, not turn the smoke
        #  green over a page it no longer reads.)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(PANEL_STUBS + PANEL_BODY, encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(PL.missing_panels(got["chat"] + got["side"]), [],
                         "the app no longer draws the three panels the check looks for")

    def test_recorded_clean_page_draws_all_three(self):
        dom = (DATA / "clean_shell" / "dom.html").read_text(encoding="utf-8")
        self.assertEqual(PL.missing_panels(dom), [])

    def test_near_misses_are_not_the_panels(self):
        self.assertTrue(PL.PC.view_drawn('<div class="model-card__name"><b>x</b></div>', "model-card__name"))
        self.assertFalse(PL.PC.view_drawn('<div class="model-card__text"><span>x</span></div>', "model-card__name"))
        self.assertFalse(PL.PC.view_drawn('<header class="chat-head"><textarea class="composer__input">'
                                          '</textarea></header>', "model-card__name"))
        dom = ('<div class="shell"><main class="chat"><textarea class="composer__input"></textarea>'
               '<header class="chat-head"></header></main>'
               '<button type="button" class="nav-item"><span>Settings</span></button></div>')
        self.assertEqual(sorted(PL.missing_panels(dom)), ["Models link", "chat box", "model line"])


class StaticFiles(unittest.TestCase):
    """which failed requests the line counts, and how they are named."""

    def test_static_paths(self):
        for path in ("/", "/index.html", "/web/app.js", "/web/md.js", "/web/sprite.svg",
                     "/web/fonts/Outfit.woff2", "/web/icon.svg", "/web/manifest.webmanifest", "/some/style.css"):
            self.assertTrue(PL.static_asset("http://h:1" + path), path)

    def test_api_paths_are_the_other_checks_job(self):
        for path in ("/health", "/metrics", "/v1/models", "/v1/chat/completions", "/api/update",
                     "/api/context", "/mcp", "/settings", "/props", "/running", "/tokenize"):
            self.assertFalse(PL.static_asset("http://h:1" + path), path)

    def test_requests_are_named_by_path_and_status(self):
        self.assertEqual(PL.describe_failure({"url": "http://h:8095/web/app.css", "status": 404}),
                         "/web/app.css 404")
        self.assertEqual(PL.describe_failure({"url": "http://h:8095/health", "error": "net::ERR_ABORTED"}),
                         "/health net::ERR_ABORTED")
        self.assertEqual(PL.describe_failure({"url": "http://h:8095/v1/models?x=1", "status": 503}),
                         "/v1/models?x=1 503")

    def test_api_failures_never_move_the_verdict(self):
        # the idle page's 503s and a dropped metrics poll stay out of the FAIL (the plan's no-model rule)
        dom = (DATA / "idle_no_model" / "dom.html").read_text(encoding="utf-8")
        ok, reason = PL.decide([], [{"url": "http://h:8095/health", "status": 503},
                                    {"url": "http://h:8095/metrics", "error": "net::ERR_CONNECTION_RESET"}], dom)
        self.assertTrue(ok, reason)

    def test_referenced_assets_are_the_pages_own_files(self):
        hrefs = PL.referenced_assets((ROOT / "serve" / "web" / "index.html").read_text(encoding="utf-8"))
        self.assertIn("web/app.js", hrefs)
        self.assertIn("web/tokens.css", hrefs)
        self.assertIn("web/manifest.webmanifest", hrefs)


class RealStaticPage(unittest.TestCase):
    """the check end to end against serve/'s static page on a throwaway localhost http.server: no API behind
    it, so the app boots into its idle state (the loading screen) and the run must PASS - the plan's one real
    browser test. Skipped without a chromium, and skipped when this PC's chromium cannot reach a local server
    (a sandboxed browser is not a page break)."""

    @classmethod
    def setUpClass(cls):
        web = ROOT / "serve"

        class H(SimpleHTTPRequestHandler):
            def __init__(self, *a, **k):
                super().__init__(*a, directory=str(web), **k)

            def send_head(self):
                if self.path.split("?")[0] in ("/", ""):       # the page is served one folder down, as server.py serves it
                    self.path = "/web/index.html"
                return super().send_head()

            def log_message(self, *a):
                pass

        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.base = "http://127.0.0.1:%d" % cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_the_static_page_loads_clean_and_says_pass(self):
        browser = PL.PC.find_browser()
        if not browser:
            self.skipTest("no chromium on this PC (the tool's own SKIP case)")
        with urllib.request.urlopen(self.base + "/web/app.js", timeout=5) as r:
            self.assertEqual(r.status, 200)                    # (the server itself is up: that much needs no browser)
        # a browser this sandboxed that it cannot reach a local server is not a page break - and the check
        # would report it as one, so probe the route first and skip when nothing arrives. A chromium that
        # hangs past the probe's timeout is precisely the pathological browser this probe exists to
        # tolerate, so it skips too (REVIEW-RESULT finding 3) - it must not escape as a test error.
        preflight = Path(tempfile.mkdtemp(prefix="page-load-preflight-"))   # unique: two concurrent suite runs
        try:
            probe = subprocess.run([browser, "--headless", "--no-sandbox", "--disable-gpu", "--no-first-run",
                                    f"--user-data-dir={preflight}",
                                    "--virtual-time-budget=5000", "--timeout=9000", "--dump-dom", self.base + "/"],
                                   capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            self.skipTest("the chromium preflight hung: it did not finish within 60 s - the check itself "
                          "cannot run on this box")
        finally:
            shutil.rmtree(preflight, ignore_errors=True)
        if 'id="app"' not in probe.stdout:
            self.skipTest(f"the chromium here cannot reach a local http server "
                          f"(sandboxed browser: {len(probe.stdout)} DOM bytes) - the check itself cannot run")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = PL.main([self.base])
        line = out.getvalue()
        self.assertEqual(rc, 0, line)
        self.assertTrue(line.startswith("PASS"), line)
        self.assertIn("drew", line)                            # the idle loading screen (no model behind it)


if __name__ == "__main__":
    unittest.main(verbosity=2)
