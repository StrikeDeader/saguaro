"""tools/test_page_check.py - P124d's page check, widened by W2 to every page the server serves: the CONSOLE-line
parser on fixed chromium logs (both formats it writes - the new 'CONSOLE:1', the old 'CONSOLE(34)' - escaped quotes,
and chromium's own WARNING lines, which are not console messages), the decision on fixed inputs (the shell, the
loading screen, a console error on either, nothing drawn, the class names that sit INSIDE .start but are not it, and
W2's view markers - a shell that drew without its page's own view is a FAIL, chat-head is not the chat view,
mon__scroll is not the Monitor, and the PAGES table is pinned to the root classes serve/web's views really render
and to the hash routes the real app.js route() lands them by), and the real check against a local
`python -m serve.server --engine mock` on a free port, which loads the chat and the #models, #monitor and
#settings pages - run only when this PC has a chromium (skipped otherwise, the tool's own SKIP case).

    python -m unittest tools.test_page_check -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import page_check as PC  # noqa: E402

# what chromium 156 writes for a page's console.error and an uncaught throw (measured against a real page)
LINE_NEW = ('[2030466:2030466:1126/004139.233634:INFO:CONSOLE:1] "manual error here", '
            'source: file:///home/ken/scratch/broken.html (1)')
LINE_UNCAUGHT = ('[2030466:2030466:1126/004139.260018:INFO:CONSOLE:1] "Uncaught TypeError: Cannot read properties '
                 'of null (reading \'x\')", source: file:///home/ken/scratch/broken.html (1)')
LINE_OLD = ('[0516/101716.835173:INFO:CONSOLE(34)] "Uncaught ReferenceError: startingView is not defined", '
            'source: http://127.0.0.1:8095/web/app.js (34)')
CHROMIUM_NOISE = ("[2021428:2021428:1126/004029.592905:WARNING:sandbox/policy/linux/sandbox_linux.cc:405] "
                  "InitializeSandbox() called with multiple threads in process gpu-process.\n"
                  "[2021381:2021381:1126/004030.093675:WARNING:ui/base/idle/idle_linux.cc:111] None of the known "
                  "D-Bus ScreenSaver services could be used.")

DOM_SHELL = '<!doctype html><html><body><div id="app"><div class="shell shell--closed"><header class="chat-head">' \
            '</header><button class="btn btn--restart">again</button></div></div></body></html>'
DOM_START = '<!doctype html><html><body><div id="app"><div class="start"><div class="start__card">' \
            '<div class="start__spin"></div><h1 class="start__title">Loading the model</h1></div></div>' \
            '</div></body></html>'
DOM_NOTHING = '<!doctype html><html lang="en"><head></head><body><div id="app"></div>' \
              '<noscript><p>Saguaro\'s page needs JavaScript.</p></noscript></body></html>'
# the same shell with one of the app's own views drawn in it (W2): the root elements carry the class the check asks
# for; the parts inside are dash/underscore-joined and must not pass for the view
DOM_CHAT = '<!doctype html><html><body><div id="app"><div class="shell"><main class="chat chat--empty">' \
           '<header class="chat-head"></header></main></div></div></body></html>'
DOM_MONITOR = '<!doctype html><html><body><div id="app"><div class="shell shell--closed"><main class="mon">' \
              '<div class="mon__scroll"><div class="mon__page"></div></div></main></div></div></body></html>'
DOM_MODELS = '<!doctype html><html><body><div id="app"><div class="shell"><main class="mon mdl">' \
             '<div class="mon__scroll"><div class="mdl__page mdl-add"></div></div></main></div></div></body></html>'
DOM_SETTINGS = '<!doctype html><html><body><div id="app"><div class="shell"><main class="chat"></main>' \
               '<div class="dialog-scrim"><div class="dialog settings" role="dialog"></div></div></div></div></body></html>'

# the Node harness for the page tests: the stubs the app's modules need off a browser (serve/test_dashboard.py's
# PageLogic harness, plus getElementById/history and a window-listener collector - the app's route() is a
# hashchange listener a test fires itself), and the body that renders each PAGES entry's view component with the
# real preact and drives the real app.js route() over the PAGES addresses.  The markup and the routed state come
# back as one JSON line; process.exit beats the post-commit effect timers, which belong to the live page (the
# chromium RealPage test below), not to the first paint this test reads.
NODE_PAGE_STUBS = """
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
Object.defineProperty(globalThis, "navigator", {value: {platform: "linux", userAgent: "node"}, configurable: true, writable: true});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
const docL = {};
globalThis.document = {documentElement: el, body: el, head: el, hidden: true, activeElement: null,
                       addEventListener: (k, f) => { (docL[k] = docL[k] || []).push(f); },
                       removeEventListener: (k, f) => { const a = docL[k] || [], i = a.indexOf(f); if (i >= 0) a.splice(i, 1); },
                       querySelector: () => null, createElement: () => el, getElementById: () => el,
                       createElementNS: (ns, t) => el,
                       createTextNode: (s) => ({nodeType: 3, nodeValue: s, data: s}),
                       contains: () => false};
globalThis.window = globalThis;
const winL = {};                                                    // (the app's window listeners: a test fires them)
globalThis.addEventListener = (k, f) => { (winL[k] = winL[k] || []).push(f); };
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
globalThis.history = {replaceState: noop};
const web = process.argv[2];
const {html, render} = await import(web + "/preact.js");
const st = await import(web + "/state.js");
"""

NODE_BODY = """
const pages = PAGES_JSON;
const esc = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
const renderAll = (v) => { if (v == null || typeof v === "boolean") return "";
  if (Array.isArray(v)) return v.map(renderAll).join("");
  if (typeof v !== "object") return esc(v);
  if (typeof v.type === "function") return renderAll(v.type(v.props));
  const at = Object.entries(v.props).filter(([k, x]) => k !== "children" && !k.startsWith("on") && x != null && x !== false)
    .map(([k, x]) => ` ${k}="${esc(x)}"`).join("");
  return `<${v.type}${at}>${renderAll(v.props.children)}</${v.type}>`; };
st.S.current = {id: 1, title: "", messages: [], system: "", thinking: null, thinkingFor: null};
st.S.metrics = null;
const pagesOut = {};
for (const p of pages) {
  const mod = await import(web + "/" + p.file);
  const cap = () => { pagesOut[p.name] = renderAll(mod[p.comp]()); return null; };   // (hooks run inside)
  render(html`<${cap}/>`, el);
}
const app = await import(web + "/app.js");
const fire = () => { for (const f of (winL.hashchange || []).slice()) f(); };
const routed = {};
for (const p of pages) {
  st.S.view = "monitor"; st.S.settings = null;      // (start on another view: every route has to move the app)
  location.hash = p.frag;
  fire();
  routed[p.name] = [st.S.view, st.S.settings];
}
const {writeSync} = await import("node:fs");
writeSync(1, JSON.stringify({pages: pagesOut, routed: routed}) + "\\n");
process.exit(0);
"""


class Parser(unittest.TestCase):
    def test_console_lines_both_formats(self):
        self.assertEqual(PC.console_errors(LINE_NEW), ["manual error here"])
        self.assertEqual(PC.console_errors(LINE_OLD), ["Uncaught ReferenceError: startingView is not defined"])

    def test_many_lines_in_order(self):
        log = "\n".join([CHROMIUM_NOISE, LINE_UNCAUGHT, LINE_NEW])
        self.assertEqual(PC.console_errors(log),
                         ["Uncaught TypeError: Cannot read properties of null (reading 'x')", "manual error here"])

    def test_chromium_own_lines_are_not_errors(self):
        # the W20 lesson: a dead page logs nothing else, a healthy one logs nothing at all - and chromium's own
        # startup WARNINGs are not console messages
        self.assertEqual(PC.console_errors(CHROMIUM_NOISE), [])
        self.assertEqual(PC.console_errors(""), [])

    def test_escaped_quotes_decode(self):
        line = ('[1:1:1126/000000.000000:INFO:CONSOLE:2] "a \\"quoted\\" thing\\nand a newline", source: '
                'http://127.0.0.1:8095/ (2)')
        self.assertEqual(PC.console_errors(line), ['a "quoted" thing\nand a newline'])


class Decision(unittest.TestCase):
    def test_shell_and_loading_screen_pass(self):
        ok, reason = PC.decide([], DOM_SHELL)
        self.assertTrue(ok)
        self.assertIn("shell", reason)
        ok, reason = PC.decide([], DOM_START)
        self.assertTrue(ok)
        self.assertIn("loading", reason)

    def test_class_names_inside_start_are_not_start(self):
        # start__card is the CARD INSIDE the loading screen; without the screen itself nothing rendered
        self.assertEqual(PC.rendered('<div class="start__card start__logo">'), "")
        self.assertEqual(PC.rendered(DOM_START), "start")
        self.assertEqual(PC.rendered(DOM_SHELL), "shell")          # shell--closed counts as the shell
        self.assertEqual(PC.rendered(DOM_NOTHING), "")

    def test_nothing_drawn_fails(self):
        ok, reason = PC.decide([], DOM_NOTHING)
        self.assertFalse(ok)
        self.assertIn("neither", reason)
        self.assertIn("30 s", reason)

    def test_console_error_fails_whatever_drew(self):
        for dom in (DOM_SHELL, DOM_START, DOM_NOTHING):
            ok, reason = PC.decide(["Uncaught TypeError: x"], dom)
            self.assertFalse(ok)
            self.assertIn("Uncaught TypeError: x", reason)
        ok, reason = PC.decide(["one", "two"], DOM_SHELL)
        self.assertIn("2 console error(s)", reason)


class ViewMarker(unittest.TestCase):
    """W2: the shell stands for every page of the one-page app - the view's own root class is what says which
    page drew, and a shell without its view (a view that throws during render) is the break this catches."""

    def test_view_tokens_are_whole_class_tokens(self):
        self.assertTrue(PC.view_drawn(DOM_CHAT, "chat"))
        self.assertTrue(PC.view_drawn(DOM_MONITOR, "mon"))
        self.assertTrue(PC.view_drawn(DOM_MODELS, "mdl"))
        self.assertTrue(PC.view_drawn(DOM_MODELS, "mon"))          # Models' main is "mon mdl" as well
        self.assertTrue(PC.view_drawn(DOM_SETTINGS, "settings"))

    def test_nearby_class_names_are_not_the_view(self):
        # chat-head is a header, mon__scroll and mdl__page are inner parts, dialog-scrim and settings-btn
        # are the scrim and a button: none of them says the VIEW drew
        self.assertFalse(PC.view_drawn('<header class="chat-head chat-head--float">', "chat"))
        self.assertFalse(PC.view_drawn('<div class="mon__scroll mon__page">', "mon"))
        self.assertFalse(PC.view_drawn('<div class="mdl__page mdl-add">', "mdl"))
        self.assertFalse(PC.view_drawn('<div class="dialog-scrim"><button class="settings-btn">', "settings"))
        self.assertFalse(PC.view_drawn(DOM_NOTHING, "chat"))

    def test_shell_without_the_view_fails(self):
        ok, reason = PC.decide([], DOM_SHELL, "mdl", "Models")     # the shell drew, the Models view did not
        self.assertFalse(ok)
        self.assertIn("shell drew", reason)
        self.assertIn("Models", reason)
        ok, reason = PC.decide([], DOM_MODELS, "mdl", "Models")    # and the right view on its page passes
        self.assertTrue(ok)
        self.assertIn("Models view", reason)
        ok, reason = PC.decide([], DOM_CHAT, "chat", "chat")
        self.assertTrue(ok)
        self.assertIn("chat view", reason)
        ok, reason = PC.decide([], DOM_SETTINGS, "settings", "Settings")
        self.assertTrue(ok)
        self.assertIn("Settings view", reason)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_pages_match_the_app(self):
        # (was a pin over serve/web/*.js's and app.js's text - the root-class markers and route()'s hash strings;
        # P1 item 7: it runs - each PAGES entry's view component renders under Node (the real module, the real
        # preact) and the check tool's own view_drawn says the page drew its view, and the real app.js route()
        # is driven over the PAGES addresses: each one lands the app on the view the table says.  A renamed root
        # class or a changed hash route trips here, not in a source grep - and the CI runners have no chromium to
        # fail the real load on, which is what the chromium RealPage test below covers where a browser exists.)
        want = {"chat": ("", "chat", "chat-view.js", "ChatPage", ["chat", None]),
                "Models": ("#models", "mdl", "models.js", "ModelsPage", ["models", None]),
                "Monitor": ("#monitor", "mon", "monitor.js", "MonitorPage", ["monitor", None]),
                "Settings": ("#settings", "settings", "settings.js", "SettingsDialog", ["monitor", "general"])}
        self.assertEqual({n for n, _, _ in PC.PAGES}, set(want))
        pages_js = json.dumps([{"name": n, "frag": want[n][0], "file": want[n][2], "comp": want[n][3]}
                               for n, _, _ in PC.PAGES])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.mjs"
            p.write_text(NODE_PAGE_STUBS + NODE_BODY.replace("PAGES_JSON", pages_js), encoding="utf-8")
            r = subprocess.run(["node", str(p), (ROOT / "serve" / "web").resolve().as_uri()],
                               capture_output=True, encoding="utf-8", timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        got = json.loads(r.stdout.strip().splitlines()[-1])
        for name, frag, view in PC.PAGES:
            w_frag, w_view, _file, _comp, want_routed = want[name]
            self.assertEqual((frag, view), (w_frag, w_view))
            with self.subTest(page=name):
                self.assertTrue(PC.view_drawn(got["pages"][name], view),
                                f"serve/web/{_file}'s {name} view no longer draws its root class {view}")
                self.assertEqual(got["routed"][name], want_routed,
                                 f"serve/web/app.js no longer routes {frag or 'the chat (no hash)'} to {want_routed}")


@unittest.skipUnless(PC.find_browser(), "no chromium on this PC (the tool's own SKIP case)")
class RealPage(unittest.TestCase):
    """the tool end to end: every page a local mock engine serves really draws - the chat, Models, Monitor and
    Settings - and the check says PASS for all four; the exact first paint that killed 1.2.2 (startingView(null)),
    or a single view whose component throws, would now be a FAIL."""

    proc = None

    @classmethod
    def setUpClass(cls):
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.log = tempfile.NamedTemporaryFile(prefix="page-check-server-", suffix=".log", delete=False)
        cls.proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock",
                                     "--port", str(cls.port)], cwd=ROOT, stdout=cls.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:                                  # any 200 from /health: the port answers (loading or loaded)
                with urllib.request.urlopen(cls.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.HTTPError, urllib.error.URLError, OSError):
                pass
            if cls.proc.poll() is not None:
                raise RuntimeError("the mock server died: " + Path(cls.log.name).read_text()[-2000:])
            time.sleep(0.3)
        raise RuntimeError("the mock server never answered /health")

    @classmethod
    def tearDownClass(cls):
        if cls.proc and cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=15)       # (the kill reaped too: unlinking without it races the dying
                                                #  process's own handles on Windows)
        cls.log.close()
        # (Windows cannot unlink a file another process still holds - a handle the server's children
        #  inherited, or a scanner's brief grip.  Give it a few beats, then let the temp folder keep
        #  the log: a leftover file is not worth failing the class over.)
        for attempt in range(6):
            try:
                Path(cls.log.name).unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.5)

    def test_every_page_load_passes(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "page_check.py"), self.base],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=600)
                           # (the child's own stdout speaks the locale's codec otherwise - cp1252 on Windows
                           #  cannot even encode the console errors decide() echoes back)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(r.stdout.startswith("PASS"), r.stdout)
        self.assertNotIn("FAIL", r.stdout)
        self.assertIn(f"PASS {self.base}: all {len(PC.PAGES)} page(s) loaded clean", r.stdout)
        for name, frag, _ in PC.PAGES:
            self.assertIn(f"PASS {self.base}{'/' + frag if frag else ''}: the page drew its {name} view", r.stdout)


if __name__ == "__main__":
    unittest.main()
