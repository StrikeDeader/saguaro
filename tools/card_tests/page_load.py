#!/usr/bin/env python3
"""tools/card_tests/page_load.py <base-url> [--key-file F] - W1: does the web page load clean, as ONE line.

The release smoke checks the server and the engine but never opened the page, so a page that throws on load ships
unnoticed (1.2.2 shipped one that died on the first paint).  tools/page_check.py widened the release line to every
page the server serves; this is the machine's own smoke version of it for tools/card_tests: it opens the chat page
in a headless browser, waits for the app to settle, and prints ONE line -

    PASS  http://127.0.0.1:8095: [chromium] chat box, model line and Models link drew
    FAIL  http://127.0.0.1:8095: [playwright] 1 console error(s), first: Uncaught TypeError: x
    FAIL  http://127.0.0.1:8095: [chromium] the shell drew without: chat box, model line
    FAIL  http://127.0.0.1:8095: [chromium] 1 failed request: /web/app.css 404
    PASS  http://127.0.0.1:8095: [chromium] idle state: the loading screen drew (no model loaded yet)
    SKIP  http://127.0.0.1:8095: neither playwright nor a chromium/chrome on this PC

PASS needs all three: no console errors (a thrown script counts), no failed request for the page's own static
files (4xx/5xx - chromium's CLI logs resource failures nowhere, so the CLI path asks the server for every static
file the loaded DOM references itself, and only playwright sees the whole network), and the main panels of the
app: the chat box (#composer-input, chat-view.js), the model line (the greeting's .model-card__name) and the
sidebar's Models link (<span>Models</span>).  A server with NO model loaded passes the same way a loaded one
does: the page boots into its idle state - the shell with its panels, or the loading screen while the engine is
still coming up - and answers /health, /metrics and the rest with real 200s, so nothing on a healthy idle page
reads as an error.  A failed request is only counted when it is one of the page's static files: the API half of
the server is the OTHER smoke checks' job (tools/card_tests/health.sh, the /v1 checks), and a page whose model is
still loading answers some endpoints with a 503 on purpose - that is the idle state, not a break.

Browser: Playwright (the sync API) when this python can import it; else a headless chromium/chrome on the PATH
or in the usual install folders - the same ones tools/page_check.py uses, loaded with --headless --dump-dom and
--enable-logging=stderr --v=0 for the console, with --virtual-time-budget to run the app's timers and waits.
The line says which ran ([playwright] or [chromium]); when playwright is importable but its launch fails, the
CLI chromium is tried before giving up; when neither can load the page, the line is SKIP with the reason and
the exit code is 0 (a PC without a browser is not a failed release - open that page by hand there).

--key-file F holds the install's API key: it is read from the file, checked against /v1/models (a refused key
is a FAIL, a 503 says the model is still loading and only notes it), and NEVER printed - the page itself needs
no key to render its shell (the app asks for it inside), exactly as in tools/page_check.py.

The wait to settle: playwright waits for load, then for the app's first frame (.shell or .start), then one
short grace so a late console line lands before the verdict - a worst case near 2x WAIT_S plus the grace in
wall time.  The CLI's virtual-time budget is the tighter cap: chromium itself stops at WAIT_S, the subprocess
timeout one notch above at WAIT_S + 15.  Neither waits on networkidle - the settled page asks /metrics once
a second forever.

Exit code: 0 on PASS and SKIP, 1 on FAIL.  No GPU is anywhere near this check, and it never loads a model.

    python3 tools/card_tests/page_load.py http://127.0.0.1:8095
    python3 tools/card_tests/page_load.py http://127.0.0.1:8095 --key-file saguaro-api-key.txt
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import shutil
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # tools/ - page_check's chromium reading
import page_check as PC                                              # noqa: E402

WAIT_S = 30                     # the wait for the app to draw (page_check's RENDER_S)
GRACE_MS = 750                  # playwright's settle after the first frame: late console lines
FAILED_RES = re.compile(r"failed to load resource", re.I)     # chromium's own wording of a dead request
UNCAUGHT = re.compile(r"^\s*Uncaught\b")     # chromium's console copy of a throw - pageerror already has it

# the main panels of the chat page, as serve/web writes them today (pinned by tools/card_tests/test_page_load.py):
# the chat box (chat-view.js Composer), the model line (the greeting's ModelCard - the page opens on an empty chat)
# and the sidebar's Models link (sidebar.js, the <span>Models</span> of the nav-item that shows the Models view).
PANELS = (
    ("chat box", lambda dom: 'id="composer-input"' in dom),
    ("model line", lambda dom: PC.view_drawn(dom, "model-card__name") or PC.view_drawn(dom, "model-btn")),
    ("Models link", lambda dom: ">Models</span>" in dom),
)

# the page's own files: what the app loads to draw (and what may not 404). Everything else the page asks
# (health, metrics, v1/*, api/*, mcp, settings, running, ...) is the API - the other smoke checks' territory.
STATIC_EXT = (".js", ".mjs", ".css", ".html", ".htm", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp",
              ".ico", ".woff", ".woff2", ".ttf", ".otf", ".webmanifest", ".map")


def have_playwright() -> bool:
    try:
        import playwright.sync_api                                    # noqa: F401
        return True
    except ImportError:
        return False


def pick_browser():
    """(how, handle): "playwright", "chromium" (handle: the binary), or (None, the SKIP reason)."""
    if have_playwright():
        return "playwright", None
    p = PC.find_browser()
    if p:
        return "chromium", p
    return None, "neither playwright (this python) nor chromium/chromium-browser/google-chrome (the PATH)"


def static_asset(url: str) -> bool:
    """is this URL one of the page's own files (the app's scripts, styles, icons, fonts, manifest)?"""
    path = urllib.parse.urlsplit(url).path or "/"
    return path in ("/", "/index.html") or path.startswith("/web/") or path.endswith(STATIC_EXT)


def describe_failure(rec) -> str:
    """one recorded network event as the line names it: '<path> 404' or '<path> net::ERR_CONNECTION_REFUSED'"""
    path = urllib.parse.urlsplit(rec["url"]).path or "/"
    q = urllib.parse.urlsplit(rec["url"]).query
    return f"{path}{'?' + q if q else ''} {rec.get('status', rec.get('error', 'failed'))}"


def missing_panels(dom: str) -> list[str]:
    return [name for name, seen in PANELS if not seen(dom)]


def decide(errors: list[str], failed: list[dict], dom: str) -> tuple[bool, str]:
    """the verdict on the fixed observations (the tests' subject): any console error fails, any failed request
    for one of the page's own static files fails, and the app must have drawn: the shell WITH its three panels,
    or the loading screen of a server whose model is not up (the idle state - no errors, so it passes)."""
    notes = []
    if errors:
        notes.append(f"{len(errors)} console error(s), first: {errors[0]}")
    dead = [f for f in failed if static_asset(f.get("url", ""))]
    if dead:
        notes.append(f"{len(dead)} failed request(s): " + "; ".join(describe_failure(f) for f in dead[:3]))
    if notes:
        return False, "; ".join(notes)
    what = PC.rendered(dom)
    if what == "shell":
        missing = missing_panels(dom)
        if missing:
            return False, "the shell drew without: " + ", ".join(missing)
        return True, "chat box, model line and Models link drew"
    if what == "start":
        return True, "idle state: the loading screen drew (no model loaded yet)"
    return False, f"neither the app shell nor the loading screen drew within {WAIT_S} s"


class _Assets(HTMLParser):
    """the static files one dumped page references: src/href of every script, stylesheet, icon, manifest, img."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.urls = []

    def handle_starttag(self, tag, attrs):
        if tag not in ("script", "link", "img", "source"):
            return
        a = dict(attrs)
        rel = (a.get("rel") or "").lower()
        if tag == "link" and rel in ("stylesheet", "icon", "manifest", "modulepreload", "preload"):
            if a.get("href"):
                self.urls.append(a["href"])
        elif tag == "link" and a.get("href"):
            pass                                     # a preconnect/alternate/…: not a file this page needs
        elif tag in ("script", "img", "source") and (a.get("src") or a.get("href")):
            self.urls.append(a.get("src") or a.get("href"))


def referenced_assets(dom: str) -> list[str]:
    p = _Assets()
    try:
        p.feed(dom)
    except Exception:
        pass                                         # a half-dumped page: probe whatever parsed
    return p.urls


def probe_assets(page_url: str, dom: str) -> list[dict]:
    """chromium's CLI writes no line for a request that 4xx/5xx or dies (measured, chromium 156), so the CLI
    path asks the server itself for every static file the loaded DOM references - a missing style, script,
    icon or font lands here as the failed request the line must name."""
    failed = []
    for href in referenced_assets(dom):
        try:
            url = urllib.parse.urljoin(page_url, href)       # relative refs resolve off the page's own URL
        except ValueError:
            continue
        if urllib.parse.urlsplit(url).netloc != urllib.parse.urlsplit(page_url).netloc or not static_asset(url):
            continue
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status >= 400:
                    failed.append({"url": url, "status": r.status})
        except urllib.error.HTTPError as e:
            failed.append({"url": url, "status": e.code})
        except (urllib.error.URLError, OSError):
            failed.append({"url": url, "error": "request failed"})
    return failed


def load_chromium(url: str, browser: str) -> tuple[str, list[str], list[dict], str]:
    """one headless CLI load: (the dumped DOM, the console errors, the failed requests, a problem - "" when
    chromium ran to the end). The same flags page_check loads with; the virtual-time budget is the settle."""
    profile = tempfile.mkdtemp(prefix="page-load-")
    try:
        url = url if urllib.parse.urlsplit(url).path else url + "/"   # an http root URL needs its "/"
        argv = [browser, "--headless", "--no-sandbox", "--disable-gpu", "--no-first-run",
                "--no-default-browser-check", f"--user-data-dir={profile}",
                "--enable-logging=stderr", "--v=0",
                f"--virtual-time-budget={WAIT_S * 1000}", f"--timeout={WAIT_S * 1000}",
                "--dump-dom", url]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=WAIT_S + 15)
        except subprocess.TimeoutExpired:
            return "", [], [], f"{browser.split('/')[-1]} did not finish within {WAIT_S + 15} s"
        problem = "" if r.returncode == 0 else f"{browser.split('/')[-1]} exited {r.returncode}"
        messages = PC.console_errors(r.stderr)
        errors = [m for m in messages if not FAILED_RES.search(m)]
        return r.stdout, errors, probe_assets(url, r.stdout), problem
    finally:
        shutil.rmtree(profile, ignore_errors=True)


def load_playwright(url: str, timeout: float) -> tuple[str, list[str], list[dict], str]:
    """one headless load through playwright - it sees the whole network, so the 4xx/5xx list is the page's own
    requests, failures and all. Raises when playwright cannot launch its browser (main() then falls back)."""
    from playwright.sync_api import sync_playwright
    errors, failed = [], []
    with sync_playwright() as pw:
        browser = None                               # the launch sits INSIDE the try below: a new_page or
        try:                                         # listener wiring that throws must not leave the
            browser = pw.chromium.launch()           # launched browser process running (REVIEW-RESULT 2)
            page = browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            # "Failed to load resource" lines are the network's copy of an event the response/requestfailed
            # listeners already record, and an "Uncaught ..." line is the console's copy of the throw the
            # pageerror listener records - keeping either would count one break twice (REVIEW-RESULT 2)
            page.on("console", lambda m: errors.append(m.text) if m.type == "error"
                    and not FAILED_RES.search(m.text) and not UNCAUGHT.match(m.text) else None)
            page.on("response", lambda r: failed.append({"url": r.url, "status": r.status}) if r.status >= 400 else None)
            page.on("requestfailed", lambda rq: failed.append({"url": rq.url, "error": rq.failure or "request failed"}))
            page.goto(url if urllib.parse.urlsplit(url).path else url + "/",
                      wait_until="load", timeout=timeout * 1000)
            try:      # the app's first frame: the shell booted or the loading screen stands (never networkidle:
                page.wait_for_selector('[class~="shell"], [class~="start"]', timeout=timeout * 1000)   # 1 s metrics)
            except Exception:
                pass
            page.wait_for_timeout(GRACE_MS)          # late console lines land inside the grace
            dom = page.content()
        finally:
            if browser is not None:                  # nothing to close when launch() itself was what threw
                browser.close()
    return dom, errors, failed, ""


def check_page(base: str, how: str, handle) -> tuple[bool, str, str]:
    """load the page once and judge it: (ok, the reason, a note - the problem text, "" when the run was clean)"""
    if how == "playwright":
        try:
            dom, errors, failed, problem = load_playwright(base, WAIT_S)      # "" when the load ran clean
        except Exception as e:                        # playwright importable but no browser for it, a refused launch...
            return None, f"playwright could not load the page ({e})", ""
    else:
        dom, errors, failed, problem = load_chromium(base, handle)
    ok, reason = decide(errors, failed, dom)
    return ok, reason, problem


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the page's address, e.g. http://127.0.0.1:8095")
    ap.add_argument("--key-file", help="a file holding the install's API key; it is checked against /v1/models "
                                       "and never printed (the page renders without it - the app asks inside)")
    a = ap.parse_args(argv)
    base = a.base.rstrip("/")

    how, handle = pick_browser()
    if how is None:
        print(f"SKIP {base}: no browser on this PC - {handle} - the page was not loaded")
        return 0

    key_note = ""
    if a.key_file:
        try:
            with open(a.key_file, encoding="utf-8-sig") as f:                # read once; never echoed
                key = f.read().strip()
        except OSError as e:
            print(f"FAIL {base}: [{how}] the key file {a.key_file} cannot be read: {e}")
            return 1
        if not key:
            key_note = " (the key file is empty, the key was not checked)"
        else:
            ok, key_note = PC.key_check(base, key)
            if not ok:
                print(f"FAIL {base}: [{how}] {key_note}")
                return 1
            key_note = f" ({key_note})"

    ok, reason, problem = check_page(base, how, handle)
    if ok is None:                                    # playwright gave up: the CLI chromium before the SKIP
        cli = PC.find_browser()
        if cli:
            how = "chromium"
            ok, reason, problem = check_page(base, "chromium", cli)
        else:
            print(f"SKIP {base}: {reason} and no chromium on the PATH either")
            return 0
    if problem:
        reason += f" ({problem})"
    print(f"{'PASS' if ok else 'FAIL'} {base}: [{how}] {reason}{key_note}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
