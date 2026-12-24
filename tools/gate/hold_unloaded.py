#!/usr/bin/env python3
"""tools/gate/hold_unloaded.py - PLAN-bench-hold-unloaded, made a real hold by PLAN card-hold: keep a fronting
llama-swap from reloading the model mid-measurement (12-20: a client request reloaded production Qwen4 on mangonel
two minutes into a Q6_K A/B; every run then failed on "1.75 GiB free").  The gate's --hold-unloaded
URL,MODEL,KEYFILE uses this:

  * before the measurement, POST <URL>/api/models/unload/<MODEL> once (the pre-unload), and take the CARD HOLD
    (tools/card_hold.py): for as long as the measurement runs, a production start on this box - llama-swap
    starting the model again for a client - refuses at once (a load that fails in a second) instead of loading
    into the measurement's cards.  The measurement's own servers pass it: the hold's token rides in their
    environment.  The hold ends with this process (a crash too) - it is never left behind;
  * no watcher (12-21: unloading again and again is not a hold - Ken): at the end ONE read of the running list -
    the model there (a production older than the card hold, which does not read it) is logged with its time, the
    run is marked "disturbed" in the gate's result JSON so the verdict can drop or flag it, and it is unloaded;
  * at the end nothing is reloaded (the caller does that): stop() releases the hold.

The API key is read from KEYFILE here and sent as the x-api-key header FROM THE FILE - never on a command line,
never in a URL, never in a log line or the result JSON (the release_gate key handling's rule; the keyfile's PATH
is recorded, its content never).  A malformed spec, a missing KEYFILE: ValueError carrying the fix (run.py turns
it into a refusal BEFORE any measurement).

Nothing here touches a card: it is plain HTTP to the fronting server (llama-swap stays up - it is never stopped).
The tests (tools/gate/test_hold_unloaded.py) run it against a fake HTTP server on 127.0.0.1 - no card, no real
llama-swap.

    from hold_unloaded import UnloadHold, parse_spec
    hold = UnloadHold(parse_spec("http://127.0.0.1:8080,Qwen4-35B-A3B-UD-Q4_K_XL,~/.config/llama-swap-claude-key"))
    hold.start()          # pre-unload + watcher
    ...                   # the measurement
    hold.stop()
    result["hold_unloaded"] = hold.summary()
"""
from __future__ import annotations

import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import card_hold as CH  # noqa: E402  (PLAN card-hold: the hold production's start path reads)

KEY_HEADER = "x-api-key"          # the repo's key header (release_gate.py / p3_exit.py's _metrics_script)
REQUEST_TIMEOUT = 10.0            # seconds per request (the unload / the running read)
INTERVAL_DEFAULT = 5.0            # (the old watcher's poll seconds: accepted, unused since PLAN card-hold)


def parse_spec(spec: str) -> dict:
    """"URL,MODEL,KEYFILE" -> {"url", "model", "keyfile"}; ValueError with the fix when the spec is not exactly
    three non-empty parts or the URL is not http(s).  Pure - the tests'."""
    parts = [p.strip() for p in (spec or "").split(",")]
    if len(parts) != 3 or not all(parts):
        raise ValueError("--hold-unloaded wants URL,MODEL,KEYFILE - three comma-separated parts, none empty: "
                         "the fronting server's base URL (http://host:port), the model id to keep unloaded "
                         "(llama-swap's own id), and a file on THIS box holding that server's API key "
                         "(an empty file is allowed: a server that takes no key); fix: e.g. "
                         "--hold-unloaded http://127.0.0.1:8080,Qwen4-35B-A3B-UD-Q4_K_XL,~/key-file")
    url, model, keyfile = parts
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"--hold-unloaded's URL {url!r} is not http(s):// - fix: the fronting server's base "
                         f"URL with its scheme and port")
    return {"url": url.rstrip("/"), "model": model, "keyfile": keyfile}


def read_key(keyfile: str) -> str:
    """The API key from KEYFILE - read here, sent as a header FROM THE FILE, never on a command line, never in
    a log (the release_gate key handling's rule).  Missing / unreadable: ValueError with the fix.  An empty
    file is allowed: the server takes no key and no header is sent."""
    try:
        return Path(keyfile).read_text(encoding="utf-8-sig").strip()
    except OSError as e:
        raise ValueError(f"--hold-unloaded's KEYFILE {keyfile} cannot be read ({e.strerror or e}) - fix: name "
                         "a file this box can read that holds the server's API key (an empty file is allowed: "
                         "a server that takes no key)")


def _urllib_request(url: str, headers: dict, method: str = "GET", timeout: float = REQUEST_TIMEOUT) -> tuple:
    """The real transport: one urllib request, -> (status, body text).  The tests inject their own (a fake HTTP
    server's, or a recorder) and never touch a network outside 127.0.0.1."""
    req = urllib.request.Request(url, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


class UnloadHold:
    """One model held unloaded around a measurement: the card hold (production's starts refuse while it lasts),
    the pre-unload, the end's one read of the running list, and the event log the result JSON's "disturbed" flag
    reads.  `request` substitutes the transport (tests pass a fake); `clock` the time source; `log` a callable for
    the per-event line (the key is never in it); `env` the environment the card hold reads and puts its token in
    (tests pass their own, with SAGUARO_HOLD_DIR).  Nothing is reloaded."""

    def __init__(self, spec: dict, *, interval: float = INTERVAL_DEFAULT, request=None, clock=time.time,
                 log=None, cards="all", env=None):
        self.url = str(spec["url"])
        self.model = str(spec["model"])
        self.keyfile = str(spec["keyfile"])
        self.key = read_key(self.keyfile)          # from the file, here - never a command line, never logged
        self.interval = float(interval)
        self._request = request or _urllib_request
        self._clock = clock
        self._log = log
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None                        # (kept for callers that read it: no watcher thread any more)
        self.events: list = []
        self.cards = cards                         # (the card hold's GPUs: the gate's config's, else all)
        self.card_hold = CH.ProcessHold("gate --hold-unloaded", f"a gate measurement with {self.model} held "
                                        f"unloaded", cards=cards, env=env)

    # -------------------------------------------------------------------------------- the requests
    def _headers(self) -> dict:
        h = {"Accept": "application/json"}
        if self.key:
            h[KEY_HEADER] = self.key               # the key rides as a header FROM THE FILE - never in a URL
        return h

    def _record(self, action: str, ok: bool, detail: str = "") -> dict:
        with self._lock:
            ev = {"t": round(float(self._clock()), 3), "action": action, "ok": bool(ok)}
            if detail:
                ev["detail"] = detail[:200]
            self.events.append(ev)
        if self._log is not None:
            self._log(f"hold-unloaded: {action} {self.model} at {ev['t']}" + ("" if ok else f" ({ev.get('detail', '')})"))
        return ev

    def unload(self, phase: str = "pre") -> bool:
        """POST <URL>/api/models/unload/<MODEL> once; True on a 2xx.  Every attempt is logged with its time -
        the pre-unload as "unload[pre]", a watcher's as "unload[watch]" (the re-unload the result JSON's
        disturbed flag counts)."""
        url = f"{self.url}/api/models/unload/{self.model}"
        try:
            status, _ = self._request(url, self._headers(), method="POST", timeout=REQUEST_TIMEOUT)
            ok = 200 <= int(status) < 300
            self._record(f"unload[{phase}]", ok, f"HTTP {status}")
            return ok
        except Exception as e:                     # a refused/unreachable front: logged, never fatal here
            self._record(f"unload[{phase}]", False, f"{type(e).__name__}: {e}")
            return False

    def running(self):
        """GET <URL>/api/models/running; True when the answer names this model, False when it does not, None
        when the read fails (an unreadable running list is unknown, never a false "not running")."""
        try:
            status, body = self._request(f"{self.url}/api/models/running", self._headers(),
                                         timeout=REQUEST_TIMEOUT)
        except Exception:
            return None
        if not (200 <= int(status) < 300):
            return None
        return self._names_model(body)

    def _names_model(self, body: str) -> bool:
        """Whether the running answer names this model: the model id as a whole token of the answer's text
        (llama-swap's JSON lists it under its id; a word boundary keeps a longer id from matching)."""
        pat = re.compile(r"(?<![\w.-])" + re.escape(self.model) + r"(?![\w.-])")
        return bool(pat.search(body or ""))

    # -------------------------------------------------------------------------------- the hold
    def start(self) -> bool:
        """The card hold, then the pre-unload: production's next start refuses from here on, so the unload stays
        an unload.  -> the pre-unload's ok.  A hold someone else has on these cards: CH.HeldError (not ours)."""
        h = self.card_hold.take()
        self._record("card-hold", True, f"{h.get('_path')} until {h.get('until')}")
        return self.unload("pre")

    def stop(self):
        """The end: one read of the running list (the model there = a production that does not read the hold:
        "running[end]", the run is disturbed, and it is unloaded once), then the hold is released.  Nothing is
        reloaded here - the caller does that.  Idempotent."""
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            if self.running():
                self._record("running[end]", False, "the model is loaded at the end of the measurement")
                self.unload("end")
        finally:
            self.card_hold.release()

    # -------------------------------------------------------------------------------- the record
    def disturbed(self) -> bool:
        """True when the model came back during the measurement (the end's read found it loaded): those runs are
        marked "disturbed"."""
        with self._lock:
            return any(ev["action"].startswith(("running[end]", "unload[watch]")) for ev in self.events)

    def summary(self) -> dict:
        """The result JSON's "hold_unloaded" record: the spec (the keyfile's PATH - its content never), the
        disturbed flag and the event log (each re-unload with its time)."""
        with self._lock:
            events = list(self.events)
        return {"url": self.url, "model": self.model, "keyfile": self.keyfile,
                "disturbed": self.disturbed(), "events": events}